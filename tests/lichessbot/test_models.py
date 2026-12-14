import torch

from lichessbot.models.cnn import ChessPolicyCNNShallow
from lichessbot.moves import MOVE_COUNT


def test_policy_model_outputs_finite_logits():
    network = ChessPolicyCNNShallow()
    scores = network(torch.zeros((4, 18, 8, 8)))

    assert scores.shape == (4, MOVE_COUNT)
    assert torch.isfinite(scores).all()
