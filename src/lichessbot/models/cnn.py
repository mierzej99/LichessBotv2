"""Shallow convolutional policy network."""

import torch
from torch import nn

from lichessbot.moves import MOVE_COUNT


class ChessPolicyCNNShallow(nn.Module):
    """Predict next-move logits over the shared move vocabulary."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(18, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Flatten(),
            nn.Linear(32 * 8 * 8, 64),
            nn.ReLU(),
            nn.Linear(64, MOVE_COUNT),
        )

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        """
        Predict unmasked move logits.

        :param boards: float32 tensor with shape (batch, 18, 8, 8)
        :return: tensor with shape (batch, MOVE_COUNT)
        """
        logits: torch.Tensor = self.layers(boards)
        return logits
