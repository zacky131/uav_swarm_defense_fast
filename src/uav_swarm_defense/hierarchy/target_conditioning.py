"""Learned low-level motion conditioned on an actor-safe assignment context."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.hierarchy.assignment_context import AssignmentContext
from uav_swarm_defense.networks.mlp import build_mlp


class TargetConditionedMotionPolicy(nn.Module):
    """Learn a bounded residual around local observed-track target guidance."""

    def __init__(self, hidden_sizes: list[int] | None = None) -> None:
        super().__init__()
        sizes = hidden_sizes or [64, 64]
        # 9 assignment features, 7 local ego features, and 2 base actions.
        self.network = build_mlp(18, sizes, 2, "tanh", 0.5, True)

    @staticmethod
    def _guidance_prior(
        observations: Tensor,
        context: AssignmentContext,
    ) -> Tensor:
        """Reproduce the local kinematic teacher without global target state."""
        relative = context.target_relative_position * observations.new_tensor([105.0, 80.0])
        relative_velocity = context.target_relative_velocity * 5.5
        lookahead = relative + 0.5 * relative_velocity
        desired_heading = torch.atan2(lookahead[:, 1], lookahead[:, 0])
        heading = torch.atan2(observations[:, 4], observations[:, 5])
        heading_error = torch.atan2(
            torch.sin(desired_heading - heading),
            torch.cos(desired_heading - heading),
        )
        turn = (2.0 * heading_error / 1.2).clamp(-1.0, 1.0)
        distance = context.target_distance * (105.0**2 + 80.0**2) ** 0.5
        desired_speed = (0.5 * distance).clamp(0.0, 8.0)
        speed = observations[:, 6] * 8.0
        acceleration = ((desired_speed - speed) / 2.0).clamp(-1.0, 1.0)
        return torch.stack((acceleration, turn), dim=-1)

    def forward(
        self,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
    ) -> Tensor:
        """Return bounded actions; invalid/no-target assignments use base motion."""
        if observations.ndim != 2 or base_actions.shape != (observations.shape[0], 2):
            raise ValueError("target-conditioned policy requires batched local observations")
        inputs = torch.cat(
            (
                context.features(),
                observations[:, :7],
                base_actions,
            ),
            dim=-1,
        )
        prior = self._guidance_prior(observations, context)
        prior_pre_tanh = torch.atanh(prior.clamp(-0.999, 0.999))
        target_actions = torch.tanh(prior_pre_tanh + 0.1 * self.network(inputs))
        return torch.where(
            context.target_valid.unsqueeze(-1),
            target_actions,
            base_actions,
        )

    def compliance_retention_loss(
        self,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
        reference_actions: Tensor,
    ) -> Tensor:
        """Penalize target-conditioned action drift during joint fine-tuning."""
        actions = self(observations, context, base_actions)
        return (actions - reference_actions).square().mean()
