"""Reproducible neural-network initialization."""

from __future__ import annotations

from torch import nn


def initialize_linear(layer: nn.Linear, gain: float = 1.0, orthogonal: bool = True) -> nn.Linear:
    """Initialize a linear layer with zero bias."""
    if orthogonal:
        nn.init.orthogonal_(layer.weight, gain)
    else:
        nn.init.xavier_uniform_(layer.weight, gain=gain)
    nn.init.zeros_(layer.bias)
    return layer
