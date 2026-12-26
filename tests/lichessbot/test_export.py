import json

import pytest
import torch

from lichessbot.engine import ENCODING_CONFIG, load_model
from lichessbot.export import export_checkpoint
from lichessbot.models import build_model
from lichessbot.models.transformer import TransformerConfig


def test_custom_transformer_round_trip(tmp_path, mocker):
    config = TransformerConfig(
        layers=2, heads=2, embedding_dim=16, feedforward_dim=32, hidden_dim=12, dropout=0.1
    )
    original = build_model(config).eval()
    checkpoint = tmp_path / 'last.pt'
    signature = {'model': config.model_dump(), **ENCODING_CONFIG}
    torch.save({'signature': signature, 'model': original.state_dict()}, checkpoint)
    client = mocker.patch('lichessbot.export.MlflowClient').return_value
    client.get_run.return_value.data.tags = {'training_checkpoint': 'last.pt'}
    client.download_artifacts.return_value = str(checkpoint)
    directory = tmp_path / 'deploy'
    export_checkpoint('transformer', directory)
    assert json.loads((directory / 'config.json').read_text()) == signature
    deployed = load_model(directory)
    boards = torch.randn(2, 18, 8, 8)
    with torch.inference_mode():
        torch.testing.assert_close(deployed(boards), original(boards))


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
