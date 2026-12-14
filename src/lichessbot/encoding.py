"""Board encoders shared by training, arena and the Lichess engine."""

import chess
import torch


ENCODING_VERSION = '1'


def planes_v1(board: chess.Board) -> torch.Tensor:
    """
    Encode a position in 18 planes with rank 8 at the top and the a-file at the left.

    :param board: position to encode
    :return: float32 tensor with white pieces, black pieces, turn, KQkq and en passant planes
    """
    planes = torch.zeros((18, 8, 8), dtype=torch.float32)
    for square, piece in board.piece_map().items():
        channel = (0 if piece.color == chess.WHITE else 6) + piece.piece_type - 1
        rank, file = divmod(square, 8)
        planes[channel, 7 - rank, file] = 1

    planes[12].fill_(board.turn == chess.WHITE)
    planes[13].fill_(board.has_kingside_castling_rights(chess.WHITE))
    planes[14].fill_(board.has_queenside_castling_rights(chess.WHITE))
    planes[15].fill_(board.has_kingside_castling_rights(chess.BLACK))
    planes[16].fill_(board.has_queenside_castling_rights(chess.BLACK))
    if board.ep_square is not None:
        rank, file = divmod(board.ep_square, 8)
        planes[17, 7 - rank, file] = 1
    return planes
