"""Learned low-level motion conditioned on an actor-safe assignment context."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from uav_swarm_defense.graph_learning.local_entities import (
    masked_values,
    structured_actor_batch_from_flat,
)
from uav_swarm_defense.hierarchy.assignment_context import (
    AssignmentContext,
    assigned_target_indicator,
)
from uav_swarm_defense.networks.entity_encoders import EntityEncoder, finite_masked_mean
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


class TargetRelationMotionPolicy(nn.Module):
    """Target-conditioned relation actor with capacity-shared entity parameters."""

    def __init__(
        self,
        max_defenders: int,
        max_attackers: int,
        hidden_size: int = 64,
        *,
        use_target_latent: bool = True,
    ) -> None:
        super().__init__()
        self.max_defenders = max_defenders
        self.max_attackers = max_attackers
        self.hidden_size = hidden_size
        self.use_target_latent = use_target_latent
        latent_size = 9 if use_target_latent else 0
        self.ego_encoder = EntityEncoder(14, hidden_size, "tanh", True)
        self.attacker_encoder = EntityEncoder(
            15 + latent_size,
            hidden_size,
            "tanh",
            True,
        )
        relation_input = 2 * hidden_size + latent_size
        self.relation_message = build_mlp(
            relation_input,
            [hidden_size],
            hidden_size,
            "tanh",
            1.0,
            True,
        )
        self.message_gate = build_mlp(
            relation_input,
            [hidden_size],
            1,
            "tanh",
            1.0,
            True,
        )
        self.ego_update = build_mlp(
            2 * hidden_size + latent_size + 2,
            [hidden_size],
            hidden_size,
            "tanh",
            1.0,
            True,
        )
        self.actor_head = build_mlp(
            hidden_size,
            [hidden_size],
            2,
            "tanh",
            0.5,
            True,
        )
        self.desired_direction_head = build_mlp(
            hidden_size,
            [hidden_size],
            2,
            "tanh",
            0.5,
            True,
        )

    def _hidden(
        self,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
    ) -> Tensor:
        structured = structured_actor_batch_from_flat(
            observations,
            self.max_defenders,
            self.max_attackers,
        )
        target_latent = context.features()
        indicator = assigned_target_indicator(context, self.max_attackers)
        latent = (
            target_latent[:, None, :].expand(-1, self.max_attackers, -1)
            if self.use_target_latent
            else observations.new_empty(observations.shape[0], self.max_attackers, 0)
        )
        attacker_input = torch.cat(
            (
                masked_values(structured.attacker_features, structured.attacker_mask),
                indicator.to(observations.dtype).unsqueeze(-1),
                latent,
            ),
            dim=-1,
        )
        ego = self.ego_encoder(structured.ego_features)
        attacker = self.attacker_encoder(attacker_input, structured.attacker_mask)
        relation_latent = latent
        relation_input = torch.cat(
            (
                ego[:, None, :].expand_as(attacker),
                attacker,
                relation_latent,
            ),
            dim=-1,
        )
        messages = self.relation_message(relation_input)
        gates = torch.sigmoid(self.message_gate(relation_input).squeeze(-1))
        gates = gates * structured.attacker_mask.to(gates.dtype)
        # The assigned relation is explicitly emphasized without suppressing
        # other observable threats needed for collision-aware motion.
        gates = gates * (1.0 + indicator.to(gates.dtype))
        aggregate = finite_masked_mean(
            messages * gates.unsqueeze(-1),
            structured.attacker_mask,
        )
        update_latent = target_latent if self.use_target_latent else target_latent[:, :0]
        return self.ego_update(torch.cat((ego, aggregate, update_latent, base_actions), dim=-1))

    def forward(
        self,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
    ) -> Tensor:
        """Return a target-guided action with learned relation residuals."""
        hidden = self._hidden(observations, context, base_actions)
        prior = TargetConditionedMotionPolicy._guidance_prior(observations, context)
        prior_pre_tanh = torch.atanh(prior.clamp(-0.999, 0.999))
        target_actions = torch.tanh(prior_pre_tanh + 0.1 * self.actor_head(hidden))
        return torch.where(
            context.target_valid.unsqueeze(-1),
            target_actions,
            base_actions,
        )

    def desired_direction(
        self,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
    ) -> Tensor:
        """Predict a normalized assigned-target direction for auxiliary training."""
        direction = self.desired_direction_head(self._hidden(observations, context, base_actions))
        return direction / torch.linalg.vector_norm(
            direction,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)

    def alignment_loss(
        self,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
    ) -> Tensor:
        """Cosine loss against the locally observed assigned-target direction."""
        predicted = self.desired_direction(observations, context, base_actions)
        desired = context.target_relative_position / torch.linalg.vector_norm(
            context.target_relative_position,
            dim=-1,
            keepdim=True,
        ).clamp_min(1e-6)
        loss = 1.0 - (predicted * desired).sum(dim=-1).clamp(-1.0, 1.0)
        valid = context.target_valid.to(loss.dtype)
        return (loss * valid).sum() / valid.sum().clamp_min(1.0)

    def compliance_retention_loss(
        self,
        observations: Tensor,
        context: AssignmentContext,
        base_actions: Tensor,
        reference_actions: Tensor,
    ) -> Tensor:
        """Penalize relation-action drift during later joint fine-tuning."""
        return (self(observations, context, base_actions) - reference_actions).square().mean()
