import pytest
import torch

from lichessbot.engine import load_model
from lichessbot.export import export_checkpoint


def test_missing_checkpoint_preserves_existing_export(tmp_path, mocker):
    client = mocker.patch('lichessbot.export.MlflowClient').return_value
    client.get_run.return_value.data.tags = {}
    existing = tmp_path / 'model.pt'
    existing.write_bytes(b'previous')
    with pytest.raises(ValueError, match='no completed checkpoint'):
        export_checkpoint('missing', tmp_path)
    assert existing.read_bytes() == b'previous'


def test_incompatible_checkpoint_is_rejected_before_deployment(tmp_path, mocker):
    checkpoint = tmp_path / 'last.pt'
    torch.save({'signature': {'model': 'policy_cnn_shallow', 'encoding_version': 'unknown'}}, checkpoint)
    client = mocker.patch('lichessbot.export.MlflowClient').return_value
    client.get_run.return_value.data.tags = {'training_checkpoint': 'last.pt'}
    client.download_artifacts.return_value = str(checkpoint)
    with pytest.raises(ValueError, match='Unsupported model or encoding'):
        export_checkpoint('incompatible', tmp_path / 'deploy')
    assert not (tmp_path / 'deploy').exists()


def test_incomplete_deployment_config_is_rejected(tmp_path):
    (tmp_path / 'config.json').write_text('{"model": "policy_cnn_shallow"}', encoding='utf-8')
    with pytest.raises(ValueError, match='Unsupported deployment config'):
        load_model(tmp_path)
