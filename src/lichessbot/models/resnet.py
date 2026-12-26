"""Small residual policy network."""

from typing import Literal

import torch
from pydantic import BaseModel, PositiveInt
from torch import nn

from lichessbot.moves import MOVE_COUNT


class ResNetConfig(BaseModel, extra='forbid', frozen=True):
    """Depth and width of the residual policy."""

    name: Literal['resnet'] = 'resnet'
    blocks: PositiveInt = 3
    channels: PositiveInt = 32
    hidden_dim: PositiveInt = 128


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


class ResNet(nn.Module):
    """Predict next-move logits with residual blocks."""

    def __init__(self, config: ResNetConfig) -> None:
        super().__init__()
        channels = config.channels
        self.layers = nn.Sequential(
            nn.Conv2d(18, channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(channels),
            nn.ReLU(),
            *(_ResidualBlock(channels) for _ in range(config.blocks)),
            nn.Flatten(),
            nn.Linear(channels * 8 * 8, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, MOVE_COUNT),
        )

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        """
        Predict unmasked move logits.

        :param boards: float32 tensor with shape (batch, 18, 8, 8)
        :return: tensor with shape (batch, MOVE_COUNT)
        """
        logits: torch.Tensor = self.layers(boards)
        return logits
