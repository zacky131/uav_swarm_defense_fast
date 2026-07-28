"""Local value critic for parameter-shared IPPO."""

from __future__ import annotations

from torch import Tensor, nn

from uav_swarm_defense.networks.mlp import build_mlp


class LocalCritic(nn.Module):
    """Estimate each defender value from its local flat observation."""

    def __init__(
        self,
        input_dim: int,
        hidden_sizes: list[int],
        activation: str = "tanh",
        orthogonal: bool = True,
        output_gain: float = 1.0,
    ) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.network = build_mlp(input_dim, hidden_sizes, 1, activation, output_gain, orthogonal)

    def forward(self, observations: Tensor) -> Tensor:
        """Return values with the final singleton dimension removed."""
        return self.network(observations).squeeze(-1)
