import sys
from pathlib import Path

from lichessbot.__main__ import main


def test_help_without_a_command(capsys):
    assert main([]) == 0
    assert 'transform' in capsys.readouterr().out


def test_train_dispatch(mocker, capsys):
    def fake_train(_config: Path, _resume: str) -> str:
        sys.stdout.write('MLflow tracking URL\n')
        return 'run-id'

    train = mocker.patch('lichessbot.train.train', side_effect=fake_train)

    assert main(['train', '--resume', 'old-run']) == 0

    train.assert_called_once_with(Path('configs/cnn_shallow.yaml'), 'old-run')
    captured = capsys.readouterr()
    assert captured.out == 'run-id\n'
    assert captured.err == 'MLflow tracking URL\n'


def test_transform_error(mocker, capsys):
    mocker.patch('lichessbot.games.transform_games', side_effect=ValueError('bad input'))

    assert main(['transform', '--input', 'bad.parquet', '--out', 'data']) == 1
    assert 'bad input' in capsys.readouterr().err
