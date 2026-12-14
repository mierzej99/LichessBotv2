"""Stable move indices and legal-move masks shared by training and play."""

import chess
import torch


MOVE_ENCODING_VERSION = '1'
_PROMOTIONS = tuple(
    chess.Move(chess.square(file, rank), chess.square(target, destination), promotion=piece)
    for rank, destination in ((6, 7), (1, 0))
    for file in range(8)
    for target in range(max(0, file - 1), min(8, file + 2))
    for piece in (chess.QUEEN, chess.ROOK, chess.BISHOP, chess.KNIGHT)
)
_BASE_SIZE = 64 * 64
_PROMOTION_IDS = {move: _BASE_SIZE + index for index, move in enumerate(_PROMOTIONS)}
MOVE_COUNT = _BASE_SIZE + len(_PROMOTIONS)


def move_index(move: chess.Move) -> int:
    """
    Encode a standard chess move with absolute board coordinates.

    :param move: move, including the promoted piece when applicable
    :return: column index in the policy output
    """
    if move.promotion is not None:
        return _PROMOTION_IDS[move]
    return move.from_square * 64 + move.to_square


def legal_move_mask(board: chess.Board) -> torch.Tensor:
    """
    Mark the policy indices that are legal in this position.

    :param board: standard chess position
    :return: bool tensor of shape (MOVE_COUNT,), all false for positions without legal moves
    """
    mask = torch.zeros(MOVE_COUNT, dtype=torch.bool)
    mask[[move_index(move) for move in board.legal_moves]] = True
    return mask
