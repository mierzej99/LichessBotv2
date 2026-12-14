import chess
import torch

from lichessbot.encoding import planes_v1


def test_planes_include_turn_castling_and_en_passant():
    board = chess.Board('r3k2r/8/8/8/4P3/8/8/R3K2R b Kq e3 0 1')
    planes = planes_v1(board)

    assert planes.shape == (18, 8, 8)
    assert planes.dtype == torch.float32
    assert planes[0, 4, 4] == 1  # White pawn on e4.
    assert planes[3, 7, 0] == 1  # White rook on a1.
    assert planes[11, 0, 4] == 1  # Black king on e8.
    assert planes[12:17, 0, 0].tolist() == [0, 1, 0, 0, 1]
    assert planes[17, 5, 4] == 1  # En passant square e3.
    assert planes[17].sum() == 1
