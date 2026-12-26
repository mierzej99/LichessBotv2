from typing import get_args

import pytest
import torch

from lichessbot.models import build_policy_model, PolicyModelName
from lichessbot.moves import MOVE_COUNT


@pytest.mark.parametrize('name', list(get_args(PolicyModelName.__value__)))
def test_policy_model_outputs_finite_logits(name):
    network = build_policy_model(name)
    scores = network(torch.zeros((4, 18, 8, 8)))

    assert scores.shape == (4, MOVE_COUNT)
    assert torch.isfinite(scores).all()


def test_unknown_model_is_rejected():
    with pytest.raises(ValueError, match='Unsupported policy model'):
        build_policy_model('unknown')
