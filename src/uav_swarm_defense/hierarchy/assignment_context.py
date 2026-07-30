"""Actor-safe target-assignment context built only from local observations."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from uav_swarm_defense.graph_learning.local_entities import (
    structured_actor_batch_from_flat,
)


@dataclass(frozen=True)
class AssignmentContext:
    """Per-defender assignment identity and locally observed target features."""

    target_slot: Tensor
    target_valid: Tensor
    target_relative_position: Tensor
    target_relative_velocity: Tensor
    target_distance: Tensor
    assignment_age: Tensor
    time_since_change: Tensor
    no_target: Tensor

    def features(self) -> Tensor:
        """Return finite neural features without encoding hidden target state."""
        return torch.cat(
            (
                self.target_valid.to(self.target_relative_position.dtype).unsqueeze(-1),
                self.target_relative_position,
                self.target_relative_velocity,
                self.target_distance.unsqueeze(-1),
                self.assignment_age.unsqueeze(-1),
                self.time_since_change.unsqueeze(-1),
                self.no_target.to(self.target_relative_position.dtype).unsqueeze(-1),
            ),
            dim=-1,
        )


def build_assignment_context(
    observations: Tensor,
    target_slot: Tensor,
    max_defenders: int,
    max_attackers: int,
    assignment_age: Tensor | None = None,
    time_since_change: Tensor | None = None,
) -> AssignmentContext:
    """Gather an assigned target only when its local observation mask is valid."""
    structured = structured_actor_batch_from_flat(
        observations,
        max_defenders,
        max_attackers,
    )
    if target_slot.shape != observations.shape[:-1]:
        raise ValueError("target slots must match the observation batch")
    no_target = target_slot == max_attackers
    in_capacity = (target_slot >= 0) & (target_slot < max_attackers)
    safe_slot = target_slot.clamp(0, max_attackers - 1)
    batch_index = torch.arange(observations.shape[0], device=observations.device)
    visible = structured.attacker_mask[batch_index, safe_slot]
    active = structured.ego_features[:, 8] > 0.5
    valid = in_capacity & visible & active
    selected = structured.attacker_features[batch_index, safe_slot]
    selected = torch.where(valid.unsqueeze(-1), selected, torch.zeros_like(selected))
    zeros = torch.zeros(
        observations.shape[0],
        dtype=observations.dtype,
        device=observations.device,
    )
    age = zeros if assignment_age is None else assignment_age.to(observations)
    changed = zeros if time_since_change is None else time_since_change.to(observations)
    if age.shape != zeros.shape or changed.shape != zeros.shape:
        raise ValueError("assignment timing must be one scalar per observation")
    return AssignmentContext(
        target_slot=target_slot.long(),
        target_valid=valid,
        target_relative_position=selected[:, 0:2],
        target_relative_velocity=selected[:, 2:4],
        target_distance=selected[:, 4],
        assignment_age=age,
        time_since_change=changed,
        no_target=no_target,
    )


def assigned_target_indicator(
    context: AssignmentContext,
    max_attackers: int,
) -> Tensor:
    """Return an actor-safe one-hot indicator over visible attacker relations."""
    indicator = torch.zeros(
        context.target_slot.shape[0],
        max_attackers,
        dtype=torch.bool,
        device=context.target_slot.device,
    )
    valid_rows = torch.nonzero(context.target_valid).flatten()
    if valid_rows.numel():
        indicator[valid_rows, context.target_slot[valid_rows]] = True
    return indicator
