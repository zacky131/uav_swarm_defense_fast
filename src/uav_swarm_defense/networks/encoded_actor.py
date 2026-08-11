"""Squashed-Gaussian action head over interchangeable actor encoders."""

from __future__ import annotations

from typing import Protocol

import torch
from torch import Tensor, nn

from uav_swarm_defense.learning.distributions import SquashedGaussian
from uav_swarm_defense.networks.mlp import build_mlp


class ActorEncoder(Protocol):
    """Minimal encoder contract shared by set and graph actors."""

    output_dim: int

    def __call__(self, observations: Tensor) -> Tensor: ...


class EncodedActor(nn.Module):
    """Apply a controlled encoder before the unchanged action distribution."""

    def __init__(
        self,
        encoder: nn.Module,
        encoder_output_dim: int,
        action_dim: int,
        head_hidden_sizes: list[int],
        activation: str,
        orthogonal: bool,
        output_gain: float,
        log_std_min: float,
        log_std_max: float,
    ) -> None:
        super().__init__()
        self.encoder = encoder
        self.observation_dim = -1
        self.action_dim = action_dim
        self.mean_network = build_mlp(
            encoder_output_dim,
            head_hidden_sizes,
            action_dim,
            activation,
            output_gain,
            orthogonal,
        )
        self.log_std = nn.Parameter(torch.zeros(action_dim))
        self.log_std_min = log_std_min
        self.log_std_max = log_std_max

    def distribution(self, observations: Tensor) -> SquashedGaussian:
        """Build the bounded policy from encoded local observations."""
        mean = self.mean_network(self.encoder(observations))
        return SquashedGaussian(
            mean,
            self.log_std.clamp(self.log_std_min, self.log_std_max),
        )

    def sample(self, observations: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.distribution(observations).sample()

    def evaluate_actions(self, observations: Tensor, actions: Tensor) -> tuple[Tensor, Tensor]:
        return self.distribution(observations).evaluate_actions(actions)

    def evaluate_pre_tanh(self, observations: Tensor, pre_tanh_actions: Tensor) -> Tensor:
        return self.distribution(observations).log_prob_from_pre_tanh(pre_tanh_actions)

    def current_policy_entropy(self, observations: Tensor) -> Tensor:
        return self.distribution(observations).current_policy_entropy()

    def deterministic(self, observations: Tensor) -> Tensor:
        return self.distribution(observations).deterministic()

    def auxiliary_loss(
        self, observations: Tensor, actions: Tensor, targets: Tensor
    ) -> Tensor | None:
        """Delegate an optional actor-specific auxiliary objective."""
        method = getattr(self.encoder, "auxiliary_loss", None)
        return None if method is None else method(observations, actions, targets)

    def diagnostics(self) -> dict[str, float]:
        """Return optional encoder diagnostics for CSV and TensorBoard logging."""
        method = getattr(self.encoder, "diagnostics", None)
        return {} if method is None else method()
