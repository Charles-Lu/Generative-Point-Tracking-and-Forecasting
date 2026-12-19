import torch.nn as nn
from timm.layers import trunc_normal_


def init_all_weights(module: nn.Module) -> None:
    """Initialize the Linear and normalization layers of `module`.

    Linear weights are truncated normal (std 0.02) and biases zero;
    LayerNorm, BatchNorm2d and RMSNorm get unit weights and zero biases where present.
    Other layers, such as convolutions, keep their own initialization.
    """
    for submodule in module.modules():
        if isinstance(submodule, nn.Linear):
            trunc_normal_(submodule.weight, std=.02)
            if submodule.bias is not None:
                nn.init.zeros_(submodule.bias)
        elif isinstance(submodule, (nn.LayerNorm, nn.BatchNorm2d)):
            if submodule.bias is not None:
                nn.init.constant_(submodule.bias, 0)
            if submodule.weight is not None:
                nn.init.constant_(submodule.weight, 1.0)
        elif isinstance(submodule, nn.RMSNorm):
            if submodule.weight is not None:
                nn.init.constant_(submodule.weight, 1.0)
