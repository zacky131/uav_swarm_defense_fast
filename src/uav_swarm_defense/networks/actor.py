"""Parameter-shared continuous motion actor."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.learning.distributions import SquashedGaussian
from uav_swarm_defense.networks.mlp import build_mlp


class SharedActor(nn.Module):
    """One shared actor for every homogeneous defender."""

    def __init__(
        self,
        observation_dim: int,
        action_dim: int,
        hidden_sizes: list[int],
        activation: str = "tanh",
        orthogonal: bool = True,
        output_gain: float = 0.01,
        log_std_min: float = -5.0,
        log_std_max: float = 2.0,
    ) -> None:
        super().__init__()
        self.observation_dim = observation_dim
        self.action_dim = action_dim
        self.mean_network = build_mlp(
            observation_dim,
            hidden_sizes,
            action_dim,
            activation,
            output_gain,
            orthogonal,
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def distribution(self, observations: Tensor) -> SquashedGaussian:
        """Build the current bounded action distribution."""
        mean = self.mean_network(observations)
        log_std = self.log_std.clamp(self.log_std_min, self.log_std_max)
        return SquashedGaussian(mean, log_std)

    def sample(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Sample bounded actions and policy statistics."""
        return self.distribution(observations).sample()

    def evaluate_actions(self, observations: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        """Evaluate stored bounded actions."""
        return self.distribution(observations).evaluate_actions(actions)

    def evaluate_pre_tanh(self, observations: Tensor, pre_tanh_actions: Tensor) -> Tensor:
        """Evaluate stored latent actions exactly under the current policy."""
        return self.distribution(observations).log_prob_from_pre_tanh(pre_tanh_actions)

    def current_policy_entropy(self, observations: Tensor) -> Tensor:
        """Estimate current squashed-policy entropy from fresh samples."""
        return self.distribution(observations).current_policy_entropy()

    def deterministic(self, observations: Tensor) -> Tensor:
        """Return deterministic local-observation-only actions."""
        return self.distribution(observations).deterministic()
