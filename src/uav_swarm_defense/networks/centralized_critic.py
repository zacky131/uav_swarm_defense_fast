"""Agent-conditioned centralized critic for MAPPO."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.networks.mlp import build_mlp


class CentralizedCritic(nn.Module):
    """Estimate values from centralized state plus each defender's ego features."""

    def __init__(
        self,
        state_dim: int,
        ego_dim: int,
        hidden_sizes: list[int],
        activation: str = "tanh",
        orthogonal: bool = True,
        output_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.state_dim = state_dim
        self.ego_dim = ego_dim
        self.input_dim = state_dim + ego_dim
        self.network = build_mlp(
            self.input_dim, hidden_sizes, 1, activation, output_gain, orthogonal
        )

    def forward(self, states: Tensor, ego_features: Tensor) -> Tensor:
        """Return values for ``[..., state_dim]`` and ``[..., ego_dim]`` inputs."""
        return self.network(torch.cat((states, ego_features), dim=-1)).squeeze(-1)
