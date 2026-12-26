from pathlib import Path

import pytest
import torch

from lichessbot.__main__ import main
from lichessbot.moves import MOVE_COUNT
from lichessbot.train import _EpochProgress, _git_commit, _NO_PROGRESS, _TrainConfig, _Training


@pytest.fixture
def config(tmp_path: Path) -> _TrainConfig:
    (tmp_path / 'dataset_info.json').write_text('{}', encoding='utf-8')
    return _TrainConfig(dataset=tmp_path, device='cpu', epochs=2)


def test_auto_device_falls_back_to_cpu(config, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config.device = 'auto'
    assert _Training(config).device.type == 'cpu'


def test_requested_cuda_must_be_available(config, monkeypatch):
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    config.device = 'cuda'
    with pytest.raises(ValueError, match='Device cuda unavailable'):
        _Training(config)


def test_both_training_splits_are_required(config, tmp_path, mocker):
    mocker.patch('lichessbot.train.PolicyDataset', return_value=[])
    with pytest.raises(ValueError, match='Training and validation splits must both have positions'):
        _Training(config).fit(tmp_path, 0, _NO_PROGRESS)


def test_illegal_target_loss_is_rejected(config):
    batch = (
        torch.zeros((1, 18, 8, 8)),
        torch.tensor([0]),
        torch.arange(MOVE_COUNT).eq(1).unsqueeze(0),
    )
    with pytest.raises(ValueError, match='non-finite training loss'):
        _Training(config).epoch([batch], training=False)


def test_resume_accepts_old_streaming_checkpoints_and_validates_settings(config, tmp_path, mocker):
    mocker.patch('mlflow.log_artifact')
    mocker.patch('mlflow.set_tag')
    training = _Training(config)
    progress = _EpochProgress(3, 384, 150.0)
    mocker.patch('mlflow.log_metrics')
    training.save(tmp_path, 1, progress, step=10, losses={'checkpoint_train_loss': 1.0})
    path = tmp_path / 'last.pt'
    checkpoint = torch.load(path, weights_only=True)
    checkpoint['signature']['model'] = 'policy_cnn_shallow'
    del checkpoint['signature']['checkpoint_eval_batches']
    checkpoint['signature'].update(model_kwargs={}, target={'kind': 'identity', 'scale': 1000})
    torch.save(checkpoint, path)
    assert training.restore(path) == (1, progress)

    config.epochs = 1
    with pytest.raises(ValueError, match='Checkpoint already reached 2'):
        training.restore(path)
    config.lr = 0.02
    with pytest.raises(ValueError, match='Resume requires the same dataset'):
        _Training(config).restore(path)


def test_missing_resume_checkpoint_is_reported(config, capsys, tmp_path, mocker):
    mocker.patch('mlflow.set_tracking_uri')
    client = mocker.patch('lichessbot.train.MlflowClient').return_value
    client.get_run.return_value.data.tags = {}
    path = tmp_path / 'train.yaml'
    path.write_text(f'dataset: {config.dataset}\ndevice: cpu\n', encoding='utf-8')
    assert main(['train', '--config', str(path), '--resume', 'old-run']) == 1
    assert 'no completed checkpoint' in capsys.readouterr().err


def test_old_single_file_dataset_has_migration_message(tmp_path, capsys):
    dataset = tmp_path / 'games.parquet'
    dataset.touch()
    path = tmp_path / 'train.yaml'
    path.write_text(f'dataset: {dataset}\n', encoding='utf-8')
    assert main(['train', '--config', str(path)]) == 1
    assert 'split Parquet directory' in capsys.readouterr().err


def test_git_unavailable(monkeypatch):
    monkeypatch.setattr('shutil.which', lambda _: None)
    assert _git_commit() == 'unavailable'
