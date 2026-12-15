"""Connect the deployed policy to lichess-bot's homemade engine interface."""

# ruff: noqa: INP001 - copied into the upstream application's root

from pathlib import Path

import chess
from chess.engine import Limit, PlayResult
from lib.engine_wrapper import MinimalEngine

from lichessbot.engine import choose_move, load_model


_MODEL = load_model(Path('deploy'))


class CNNEngine(MinimalEngine):
    """Play the highest-scoring legal move from the exported CNN."""

    def search(
        self,
        board: chess.Board,
        time_limit: Limit,  # noqa: ARG002 - required by the upstream interface
        ponder: bool,  # noqa: ARG002, FBT001
        draw_offered: bool,  # noqa: ARG002, FBT001
        root_moves: PlayResult | list[chess.Move],
    ) -> PlayResult:
        """Return the chosen move to lichess-bot."""
        candidates = root_moves if isinstance(root_moves, list) else None
        return PlayResult(choose_move(_MODEL, board, candidates), None)
