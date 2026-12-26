"""Transformer policy networks with one token per board square."""

from typing import Literal, Self

import torch
from pydantic import BaseModel, Field, model_validator, PositiveInt
from torch import nn

from lichessbot.moves import MOVE_COUNT


class TransformerConfig(BaseModel, extra='forbid', frozen=True):
    """Dimensions of the board transformer and its policy head."""

    name: Literal['transformer'] = 'transformer'
    layers: PositiveInt = 3
    embedding_dim: PositiveInt = 64
    heads: PositiveInt = 4
    feedforward_dim: PositiveInt = 128
    dropout: float = Field(default=0.0, ge=0, lt=1)
    hidden_dim: PositiveInt = 64

    @model_validator(mode='after')
    def _validate_heads(self) -> Self:
        if self.embedding_dim % self.heads:
            msg = 'embedding_dim must be divisible by heads'
            raise ValueError(msg)
        return self


class Transformer(nn.Module):
    """Predict next-move logits with a transformer encoder."""

    def __init__(self, config: TransformerConfig) -> None:
        super().__init__()
        squares = 8 * 8
        width = config.embedding_dim
        self.square_embedding = nn.Linear(18, width)
        self.position_embedding = nn.Parameter(torch.empty(1, squares, width))
        nn.init.normal_(self.position_embedding, std=0.02)
        self.encoder = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=config.heads,
                    dim_feedforward=config.feedforward_dim,
                    dropout=config.dropout,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(config.layers)
            ),
            nn.LayerNorm(width),
        )
        self.policy = nn.Sequential(
            nn.Flatten(),
            nn.Linear(squares * width, config.hidden_dim),
            nn.GELU(),
            nn.Linear(config.hidden_dim, MOVE_COUNT),
        )

    def forward(self, boards: torch.Tensor) -> torch.Tensor:
        """
        Predict unmasked move logits.

        :param boards: float32 tensor with shape (batch, 18, 8, 8)
        :return: tensor with shape (batch, MOVE_COUNT)
        """
        squares = boards.flatten(2).transpose(1, 2)
        tokens = self.square_embedding(squares) + self.position_embedding
        logits: torch.Tensor = self.policy(self.encoder(tokens))
        return logits
