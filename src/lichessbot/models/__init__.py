"""Chess policy models."""

from typing import Literal

from torch import nn

from lichessbot.models.cnn import ChessPolicyCNNShallow
from lichessbot.models.resnet import ChessPolicyResNetSmall
from lichessbot.models.transformer import ChessPolicyTransformerDeep, ChessPolicyTransformerSmall


type PolicyModelName = Literal[
    'policy_cnn_shallow',
    'policy_resnet_small',
    'policy_transformer_small',
    'policy_transformer_deep',
]

_MODELS: dict[str, type[nn.Module]] = {
    'policy_cnn_shallow': ChessPolicyCNNShallow,
    'policy_resnet_small': ChessPolicyResNetSmall,
    'policy_transformer_small': ChessPolicyTransformerSmall,
    'policy_transformer_deep': ChessPolicyTransformerDeep,
}


def build_policy_model(name: str) -> nn.Module:
    """
    Create a policy model by its training and deployment name.

    :param name: configured policy name
    :return: policy network with freshly initialized weights
    """
    model = _MODELS.get(name)
    if model is None:
        msg = f'Unsupported policy model: {name}'
        raise ValueError(msg)
    return model()
