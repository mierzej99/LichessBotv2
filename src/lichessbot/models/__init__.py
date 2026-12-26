"""Chess policy models."""

from typing import Annotated

from pydantic import BeforeValidator, Field, TypeAdapter
from torch import nn, Tensor

from lichessbot.models.cnn import CNN, CNNConfig
from lichessbot.models.resnet import ResNet, ResNetConfig
from lichessbot.models.transformer import Transformer, TransformerConfig


_LEGACY = {
    'policy_cnn_shallow': CNNConfig(),
    'policy_resnet_small': ResNetConfig(),
    'policy_transformer_small': TransformerConfig(),
    'policy_transformer_deep': TransformerConfig(layers=6),
}


def _expand_preset(value: object) -> object:
    return _LEGACY.get(value, value) if isinstance(value, str) else value


type ModelConfig = Annotated[
    CNNConfig | ResNetConfig | TransformerConfig,
    Field(discriminator='name'),
    BeforeValidator(_expand_preset),
]
_CONFIG: TypeAdapter[ModelConfig] = TypeAdapter(ModelConfig)


def saved_model_config(value: object, weights: dict[str, Tensor]) -> ModelConfig:
    """Read a checkpoint or deployment, including both historical ResNet head widths."""
    if value == 'policy_resnet_small' and 'layers.9.weight' in weights:
        return ResNetConfig(hidden_dim=weights['layers.9.weight'].shape[1])
    return _CONFIG.validate_python(value)


def build_model(config: ModelConfig) -> nn.Module:
    """
    Create the same architecture for training, export and play.

    :param config: validated architecture parameters
    :return: policy network with freshly initialized weights
    """
    if isinstance(config, CNNConfig):
        return CNN(config)
    if isinstance(config, ResNetConfig):
        return ResNet(config)
    return Transformer(config)
