"""Configurable feed-forward MLP construction."""

from __future__ import annotations

from torch import nn

from uav_swarm_defense.networks.initialization import initialize_linear


def build_mlp(
    input_dim: int,
    hidden_sizes: list[int],
    output_dim: int,
    activation: str = "tanh",
    output_gain: float = 1.0,
    orthogonal: bool = True,
) -> nn.Sequential:
    """Build an initialized MLP."""
    activation_type: type[nn.Module] = nn.Tanh if activation == "tanh" else nn.ReLU
    layers: list[nn.Module] = []
    previous = input_dim
    hidden_gain = 2**0.5
    for width in hidden_sizes:
        layers.extend(
            [
                initialize_linear(nn.Linear(previous, width), hidden_gain, orthogonal),
                activation_type(),
            ]
        )
        previous = width
    layers.append(initialize_linear(nn.Linear(previous, output_dim), output_gain, orthogonal))
    return nn.Sequential(*layers)
