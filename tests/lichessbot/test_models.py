from pathlib import Path

import pytest
import torch
import yaml
from pydantic import ValidationError

from lichessbot.models import build_model, saved_model_config
from lichessbot.moves import MOVE_COUNT
from lichessbot.train import _TrainConfig


@pytest.mark.parametrize('preset', ['cnn_shallow', 'resnet_small', 'transformer', 'transformer_deep'])
def test_policy_model_outputs_finite_logits(preset):
    config = _TrainConfig.model_validate(yaml.safe_load(Path(f'configs/{preset}.yaml').read_text()))
    legacy = 'policy_transformer_small' if preset == 'transformer' else f'policy_{preset}'
    assert _TrainConfig.model_validate({'dataset': 'games', 'model': legacy}).model == config.model
    network = build_model(config.model)
    scores = network(torch.zeros((4, 18, 8, 8)))

    assert scores.shape == (4, MOVE_COUNT)
    assert torch.isfinite(scores).all()


@pytest.mark.parametrize(
    'model',
    [
        {'name': 'unknown'},
        {'name': 'cnn', 'blocks': 3},
        {'name': 'resnet', 'channels': 0},
        {'name': 'transformer', 'embedding_dim': 32, 'heads': 3},
        {'name': 'transformer', 'dropout': 1},
    ],
)
def test_invalid_architecture_is_rejected(model):
    with pytest.raises(ValidationError):
        _TrainConfig.model_validate({'dataset': 'games', 'model': model})


@pytest.mark.parametrize('width', [64, 128])
def test_legacy_resnet_head_width_is_inferred_from_weights(width):
    original = saved_model_config({'name': 'resnet', 'hidden_dim': width}, {})
    weights = build_model(original).state_dict()
    restored = saved_model_config('policy_resnet_small', weights)
    assert restored == original
    build_model(restored).load_state_dict(weights)
