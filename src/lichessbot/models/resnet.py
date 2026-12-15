"""Small residual policy network."""

import torch
from torch import nn

from lichessbot.moves import MOVE_COUNT


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            nn.Conv2d(channels, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
        )

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        return torch.relu(boards + self.layers(boards))


class ChessPolicyResNetSmall(nn.Module):
    """Predict next-move logits with three residual blocks."""

    def __init__(self) -> None:
        super().__init__()
        channels = 32
        self.layers = nn.Sequential(
            nn.Conv2d(18, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            _ResidualBlock(channels),
            _ResidualBlock(channels),
            _ResidualBlock(channels),
            nn.Flatten(),
            nn.Linear(channels * 8 * 8, 128),
            nn.ReLU(),
            nn.Linear(128, MOVE_COUNT),
        )

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        """
        Predict unmasked move logits.

        :param boards: float32 tensor with shape (batch, 18, 8, 8)
        :return: tensor with shape (batch, MOVE_COUNT)
        """
        logits: torch.Tensor = self.layers(boards)
        return logits
