"""Load a deployed policy and choose legal moves on CPU."""

import json
from pathlib import Path

import chess
import torch
from torch import nn

from lichessbot.encoding import ENCODING_VERSION, planes_v1
from lichessbot.models import build_model, saved_model_config
from lichessbot.moves import MOVE_ENCODING_VERSION, move_index


ENCODING_CONFIG = {
    'encoding_version': ENCODING_VERSION,
    'move_encoding_version': MOVE_ENCODING_VERSION,
}


def load_model(directory: Path) -> nn.Module:
    """
    Load weights in inference mode from the deployment directory.

    :param directory: location of config.json and model.pt
    :return: CPU policy model
    """
    config = json.loads((directory / 'config.json').read_text(encoding='utf-8'))
    architecture = config.get('model') if isinstance(config, dict) else None
    if architecture is None or config != {'model': architecture, **ENCODING_CONFIG}:
        msg = f'Unsupported deployment config in {directory}'
        raise ValueError(msg)
    weights = torch.load(directory / 'model.pt', map_location='cpu', weights_only=True)
    model = build_model(saved_model_config(architecture, weights))
    model.load_state_dict(weights)
    return model.eval()


@torch.inference_mode()
def choose_move(
    model: nn.Module,
    board: chess.Board,
    root_moves: list[chess.Move] | None = None,
) -> chess.Move | None:
    """
    Pick the highest-scoring legal move among the permitted candidates.

    :param model: deployed policy model
    :param board: current position
    :param root_moves: optional restriction on candidate moves
    :return: best eligible move, or None if there are no candidates
    """
    candidates = [move for move in board.legal_moves if root_moves is None or move in root_moves]
    if not candidates:
        return None
    logits = model(planes_v1(board).unsqueeze(0))[0]
    scores = logits[[move_index(move) for move in candidates]]
    return candidates[int(scores.argmax().item())]
