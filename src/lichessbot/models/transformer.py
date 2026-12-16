"""Transformer policy networks with one token per board square."""

import torch
from torch import nn

from lichessbot.moves import MOVE_COUNT


class _ChessPolicyTransformer(nn.Module):
    """Predict next-move logits with a transformer encoder."""

    def __init__(self, encoder_layers: int) -> None:
        super().__init__()
        squares = 8 * 8
        width = 64
        self.square_embedding = nn.Linear(18, width)
        self.position_embedding = nn.Parameter(torch.empty(1, squares, width))
        nn.init.normal_(self.position_embedding, std=0.02)
        self.encoder = nn.Sequential(
            *(
                nn.TransformerEncoderLayer(
                    d_model=width,
                    nhead=4,
                    dim_feedforward=128,
                    dropout=0.0,
                    activation='gelu',
                    batch_first=True,
                    norm_first=True,
                )
                for _ in range(encoder_layers)
            ),
            nn.LayerNorm(width),
        )
        self.policy = nn.Sequential(
            nn.Flatten(),
            nn.Linear(squares * width, width),
            nn.GELU(),
            nn.Linear(width, MOVE_COUNT),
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


class ChessPolicyTransformerSmall(_ChessPolicyTransformer):
    """Transformer with three encoder blocks."""

    def __init__(self) -> None:
        super().__init__(encoder_layers=3)


class ChessPolicyTransformerDeep(_ChessPolicyTransformer):
    """Transformer with six encoder blocks."""

    def __init__(self) -> None:
        super().__init__(encoder_layers=6)
