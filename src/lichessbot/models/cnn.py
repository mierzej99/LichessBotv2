"""Shallow convolutional policy network."""

from typing import Literal

import torch
from pydantic import BaseModel, PositiveInt
from torch import nn

from lichessbot.moves import MOVE_COUNT


class CNNConfig(BaseModel, extra='forbid', frozen=True):
    """Dimensions of the two-layer convolutional policy."""

    name: Literal['cnn'] = 'cnn'
    channels: PositiveInt = 32
    hidden_dim: PositiveInt = 64


class CNN(nn.Module):
    """Predict next-move logits over the shared move vocabulary."""

    def __init__(self, config: CNNConfig) -> None:
        super().__init__()
        channels = config.channels
        self.layers = nn.Sequential(
            nn.Conv2d(18, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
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
