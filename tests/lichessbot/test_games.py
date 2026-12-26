import hashlib
import io
import json
import random
from collections.abc import Iterator
from pathlib import Path

import chess
import mlflow
import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import pytest
import torch

from lichessbot import games
from lichessbot.__main__ import main
from lichessbot.engine import choose_move, load_model
from lichessbot.moves import legal_move_mask, MOVE_COUNT, move_index
from lichessbot.train import _EpochProgress, _Training


def _sample_games() -> Iterator[list[str]]:
    rng = random.Random(42)  # noqa: S311 - repeatable synthetic chess games
    for _ in range(300):
        board = chess.Board()
        moves = []
        for _ in range(24):
            legal = list(board.legal_moves)
            if not legal:
                break
            move = rng.choice(legal)
            moves.append(move.uci())
            board.push(move)
        yield moves


def write_games(path: Path) -> None:
    rows = [[], None, ['0000'], ['e2e4', 'e2e5'], *_sample_games()]
    pq.write_table(pa.table({'moves_uci': rows}), path)


def test_transform_games_groups_splits_and_labels_legal_moves(tmp_path):
    raw = tmp_path / 'raw.parquet'
    write_games(raw)
    assert (
        main([
            'transform',
            '--source',
            'games',
            '--input',
            str(raw),
            '--out',
            str(tmp_path),
        ])
        == 0
    )
    path = tmp_path / 'games'
    metadata = json.loads((path / 'dataset_info.json').read_text(encoding='utf-8'))
    assert metadata['max_games'] is None
    expected = [0, 0, 0]
    samples = list(_sample_games())
    for moves in samples:
        expected[games._examples(moves)[0][2]] += 1
    assert sum(split['rows'] for split in metadata['splits'].values()) == sum(map(len, samples))
    for split, game_count in zip(games.SPLITS, expected, strict=True):
        table = pq.read_table(path / f'{split}.parquet')
        assert table['fen'].to_pylist().count(chess.STARTING_FEN) == game_count

    validation = games.PolicyDataset(path, split='val', batch_size=16)
    boards, labels, mask = next(iter(validation))
    assert boards.shape == (16, 18, 8, 8)
    assert mask.gather(1, labels[:, None]).all()
    with pytest.raises(FileExistsError, match='already exists'):
        games.transform_games(games.GamesConfig(raw=raw), path)


def test_stream_shuffle_and_resume_with_workers(tmp_path, monkeypatch):
    raw = tmp_path / 'raw.parquet'
    write_games(raw)
    monkeypatch.setattr(games, '_ROW_GROUP_SIZE', 32)
    path = games.transform_games(games.GamesConfig(raw=raw), tmp_path / 'games')
    stream = games.PolicyDataset(path, split='val', batch_size=7)
    stream.set_order(seed=5, start_batch=0)
    expected = [labels.tolist() for _, labels, _ in stream]
    stream.set_order(seed=5, start_batch=3)
    loader = torch.utils.data.DataLoader(stream, batch_size=None, num_workers=2)
    assert [labels.tolist() for _, labels, _ in loader] == expected[3:]

    stream.set_order(seed=6, start_batch=0)
    assert [labels.tolist() for _, labels, _ in stream] != expected


def test_download_is_verified_and_reused(tmp_path, monkeypatch, mocker):
    destination = tmp_path / 'raw' / 'games.parquet'
    payload = b'game file'
    monkeypatch.setattr(games, '_GAMES_SHA256', hashlib.sha256(payload).hexdigest())
    download = mocker.patch(
        'lichessbot.games.urlopen',
        side_effect=[io.BytesIO(b'incomplete'), io.BytesIO(payload)],
    )
    with pytest.raises(ValueError, match='does not match the pinned'):
        games._raw_file(destination)
    assert not destination.exists()
    assert games._raw_file(destination).read_bytes() == payload
    assert games._raw_file(destination) == destination
    assert download.call_count == 2


def test_invalid_games_file_and_empty_sample_are_rejected(tmp_path):
    raw = tmp_path / 'raw.parquet'
    policy = tmp_path / 'policy'
    config = games.GamesConfig(raw=raw)
    pq.write_table(pa.table({'wrong': ['x']}), raw)
    with pytest.raises(ValueError, match='moves_uci column'):
        games.transform_games(config, policy)
    pq.write_table(pa.table({'moves_uci': [['e2e4']]}), raw)
    with pytest.raises(ValueError, match='needs train and validation positions'):
        games.transform_games(config, policy)
    assert not policy.exists()
    policy.mkdir()
    pq.write_table(pa.table({'fen': [], 'move': []}), policy / 'val.parquet')
    with pytest.raises(ValueError, match='Incompatible move encoding'):
        games.PolicyDataset(policy, split='val', batch_size=16)


def test_mask_distinguishes_promotions_and_zeroes_illegal_probabilities():
    board = chess.Board('4k3/P7/8/8/8/8/8/4K2R w K - 0 1')
    promotions = [chess.Move.from_uci(f'a7a8{piece}') for piece in 'qrbn']
    mask = legal_move_mask(board)
    assert mask.shape == (MOVE_COUNT,)
    assert len({move_index(move) for move in promotions}) == len(promotions)
    assert all(mask[move_index(move)] for move in promotions)
    assert mask[move_index(chess.Move.from_uci('e1g1'))]
    assert mask.sum() == board.legal_moves.count()
    probabilities = torch.zeros(MOVE_COUNT).masked_fill(~mask, -torch.inf).softmax(dim=0)
    assert not probabilities[~mask].any()
    assert torch.isclose(probabilities.sum(), torch.tensor(1.0))


def _check_deployment(run_id: str, expected: torch.Tensor, directory: Path) -> None:
    assert main(['export', '--run', run_id, '--out', str(directory)]) == 0
    deployed = load_model(directory)
    torch.testing.assert_close(deployed(torch.zeros((3, 18, 8, 8))), expected)
    board = chess.Board()
    move = choose_move(deployed, board)
    assert move is not None
    assert move in board.legal_moves
    assert choose_move(deployed, board, [chess.Move.from_uci('e2e5')]) is None


@pytest.mark.filterwarnings(
    'ignore:The ``noload`` loader strategy is deprecated:sqlalchemy.exc.SADeprecationWarning',
)
def test_policy_trains_resumes_and_reuses_prepared_data(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv('MLFLOW_TRACKING_URI', 'sqlite:///policy.db')
    tracking_uri = mlflow.get_tracking_uri()
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    raw = tmp_path / 'raw.parquet'
    write_games(raw)
    config = tmp_path / 'train.yaml'
    config.write_text(
        'model: {name: cnn, channels: 12, hidden_dim: 24}\ndataset: games\ndevice: cpu\n'
        'batch_size: 256\ncheckpoint_every_batches: 2\ncheckpoint_eval_batches: 1\n'
        'games: {raw: raw.parquet}\n',
        encoding='utf-8',
    )
    args = ['train', '--config', str(config)]
    try:
        with monkeypatch.context() as interrupted:
            save = _Training.save

            def save_and_interrupt(
                training: _Training,
                work: Path,
                epoch: int,
                progress: _EpochProgress,
                *,
                step: int,
                losses: dict[str, float],
            ) -> None:
                save(training, work, epoch, progress, step=step, losses=losses)
                msg = 'interrupted after checkpoint'
                raise RuntimeError(msg)

            interrupted.setattr(_Training, 'save', save_and_interrupt)
            assert main(args) == 1
        assert 'interrupted after checkpoint' in capsys.readouterr().err
        client = mlflow.MlflowClient()
        experiment = client.get_experiment_by_name('chess-policy')
        assert experiment is not None
        interrupted_run = client.search_runs([experiment.experiment_id])[0]
        run_id = interrupted_run.info.run_id
        assert interrupted_run.data.params['model.channels'] == '12'
        assert interrupted_run.data.tags['training_checkpoint'].endswith('/batch-000000002/last.pt')
        assert interrupted_run.data.metrics.keys() == {'checkpoint_train_loss', 'checkpoint_val_loss'}

        raw.unlink()
        assert main([*args, '--resume', run_id]) == 0
        assert capsys.readouterr().out.strip() == run_id
        assert not raw.exists()
        assert client.get_model_version_by_alias('chess-policy', 'challenger').run_id == run_id
        model = mlflow.pytorch.load_model('models:/chess-policy@challenger')
        scores = model(torch.zeros((3, 18, 8, 8)))
        assert scores.shape == (3, MOVE_COUNT)
        _check_deployment(run_id, scores, tmp_path / 'deploy')
        assert main([*args, '--resume', run_id]) == 0
        capsys.readouterr()

        batches = len(games.PolicyDataset(tmp_path / 'games', split='train', batch_size=256))
        steps = sorted({*range(2, batches + 1, 2), batches})
        for key in ('checkpoint_train_loss', 'checkpoint_val_loss'):
            assert [metric.step for metric in client.get_metric_history(run_id, key)] == steps

        assert main(args) == 0
        uninterrupted = capsys.readouterr().out.strip()
        assert client.get_run(run_id).data.metrics == client.get_run(uninterrupted).data.metrics
    finally:
        mlflow.set_tracking_uri(tracking_uri)
        torch.set_num_threads(threads)
