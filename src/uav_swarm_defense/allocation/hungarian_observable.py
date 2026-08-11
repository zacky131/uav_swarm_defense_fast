"""Switching-aware Hungarian allocation from fused observable tracks."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import Tensor

from uav_swarm_defense.allocation.projection import (
    allocation_mask,
    hard_project,
)
from uav_swarm_defense.allocation.schema import (
    HardAssignment,
    ObservableAllocationState,
)


@dataclass(frozen=True)
class ObservableHungarianConfig:
    """Observable pair costs and reassignment thresholds."""

    distance_weight: float = 1.0
    relative_velocity_weight: float = 0.10
    urgency_weight: float = 0.80
    switching_weight: float = 0.20
    pursuit_weight: float = 0.15
    collision_weight: float = 0.10
    boundary_weight: float = 0.10
    dummy_cost: float = 1.25
    minimum_dwell_steps: int = 10
    maximum_dwell_steps: int = 60
    urgency_override: float = 0.30
    hysteresis: float = 0.10
    grace_steps: int = 10
    periodic_steps: int = 30
    mode: str = "event"


def observable_cost_matrix(
    state: ObservableAllocationState,
    config: ObservableHungarianConfig,
) -> Tensor:
    """Return defender-by-threat costs from observable features only."""
    defender = state.defenders.features
    threat = state.threats.features
    defenders = defender.shape[0]
    threats = threat.shape[0]
    defender_position = defender[:, 0:2]
    threat_position = threat[:, 0:2]
    relative = threat_position[None, :, :] - defender_position[:, None, :]
    distance = torch.linalg.vector_norm(relative, dim=-1) / (2.0**1.5)
    defender_velocity = defender[:, 2:4]
    relative_velocity = threat[None, :, 2:4] - defender_velocity[:, None, :]
    velocity = torch.linalg.vector_norm(relative_velocity, dim=-1) / 2.0
    urgency_cost = 1.0 - threat[None, :, 4]
    previous = state.previous_assignment[:, None]
    target_indexes = torch.arange(threats)[None, :]
    switching = (previous >= 0) & (previous != target_indexes)
    heading = torch.stack((defender[:, 5], defender[:, 4]), dim=-1)
    desired = relative / torch.linalg.vector_norm(
        relative,
        dim=-1,
        keepdim=True,
    ).clamp_min(1e-6)
    pursuit = 0.5 * (1.0 - (heading[:, None, :] * desired).sum(dim=-1).clamp(-1.0, 1.0))
    pairwise = torch.cdist(defender_position, defender_position)
    pairwise.fill_diagonal_(float("inf"))
    nearest = (
        pairwise.min(dim=-1).values if defenders > 1 else torch.full((defenders,), float("inf"))
    )
    collision = torch.exp(-nearest / 0.15)[:, None] * pursuit
    boundary = torch.clamp(
        (threat_position[:, 1].abs() - 0.80) / 0.20,
        0.0,
        1.0,
    )[None, :]
    cost = (
        config.distance_weight * distance
        + config.relative_velocity_weight * velocity
        + config.urgency_weight * urgency_cost
        + config.switching_weight * switching
        + config.pursuit_weight * pursuit
        + config.collision_weight * collision
        + config.boundary_weight * boundary
    )
    real_mask = allocation_mask(state)[:, :threats]
    return cost.masked_fill(~real_mask, float("inf"))


class ObservableHungarianAllocator:
    """Stateful event-triggered one-to-one observable allocator."""

    def __init__(self, config: ObservableHungarianConfig) -> None:
        if config.mode not in {"static", "periodic", "event", "hybrid"}:
            raise ValueError("unsupported Hungarian reassignment mode")
        self.config = config
        self.previous = torch.empty(0, dtype=torch.long)
        self.dwell = torch.empty(0, dtype=torch.long)
        self.invalid_steps = torch.empty(0, dtype=torch.long)
        self.last_step = -1

    def reset(self, defender_count: int) -> None:
        """Clear assignment memory for a new episode."""
        self.previous = torch.full((defender_count,), -1, dtype=torch.long)
        self.dwell = torch.zeros(defender_count, dtype=torch.long)
        self.invalid_steps = torch.zeros(defender_count, dtype=torch.long)
        self.last_step = -1

    def _full_projection(
        self,
        state: ObservableAllocationState,
        cost: Tensor,
        mask: Tensor,
    ) -> HardAssignment:
        defenders = state.defenders.active_mask.numel()
        threats = state.threats.valid_mask.numel()
        scores = torch.full(
            (defenders, threats + defenders),
            -self.config.dummy_cost,
        )
        scores[:, :threats] = -cost
        for defender in range(defenders):
            scores[defender, threats + defender] = (
                -self.config.dummy_cost if state.defenders.active_mask[defender] else 0.0
            )
        return hard_project(scores, mask, threats)

    def select(
        self,
        state: ObservableAllocationState,
        step: int,
    ) -> HardAssignment:
        """Select feasible targets and retain stable assignments when allowed."""
        defenders = state.defenders.active_mask.numel()
        threats = state.threats.valid_mask.numel()
        if self.previous.numel() != defenders:
            self.reset(defenders)
        state = ObservableAllocationState(
            state.defenders,
            state.threats,
            self.previous.clone(),
            self.dwell.to(torch.float32),
        )
        mask = allocation_mask(state)
        cost = observable_cost_matrix(state, self.config)
        candidate = self._full_projection(state, cost, mask)
        active = state.defenders.active_mask.bool() & state.defenders.communication_mask.bool()
        rows = torch.arange(defenders)
        previous_real = (self.previous >= 0) & (self.previous < threats)
        safe_previous = self.previous.clamp(0, max(threats - 1, 0))
        previous_valid = (
            previous_real & mask[rows, safe_previous]
            if threats
            else torch.zeros(defenders, dtype=torch.bool)
        )
        self.invalid_steps = torch.where(
            previous_real & ~previous_valid,
            self.invalid_steps + max(step - self.last_step, 1),
            torch.zeros_like(self.invalid_steps),
        )
        periodic = self.last_step < 0 or step - self.last_step >= self.config.periodic_steps
        locked = torch.zeros(defenders, dtype=torch.bool)
        for defender in range(defenders):
            if not active[defender] or not previous_real[defender]:
                continue
            if not previous_valid[defender]:
                locked[defender] = self.invalid_steps[defender] <= self.config.grace_steps
                continue
            old = int(self.previous[defender])
            new = int(candidate.targets[defender])
            urgency_gain = (
                float(state.threats.features[new, 4]) - float(state.threats.features[old, 4])
                if new >= 0
                else 0.0
            )
            candidate_gain = float(cost[defender, old] - cost[defender, new]) if new >= 0 else 0.0
            event = (
                bool(self.dwell[defender] >= self.config.maximum_dwell_steps)
                or urgency_gain >= self.config.urgency_override
                or candidate_gain >= self.config.hysteresis
            )
            if self.config.mode == "static":
                trigger = False
            elif self.config.mode == "periodic":
                trigger = periodic
            elif self.config.mode == "hybrid":
                trigger = event or periodic
            else:
                trigger = event
            minimum_lock = (
                bool(self.dwell[defender] < self.config.minimum_dwell_steps)
                and urgency_gain < self.config.urgency_override
            )
            locked[defender] = minimum_lock or not trigger
        modified_mask = mask.clone()
        modified_scores = torch.full_like(mask, -1e9, dtype=torch.float32)
        modified_scores[mask] = -self.config.dummy_cost
        finite = torch.isfinite(cost)
        modified_scores[:, :threats][finite] = -cost[finite]
        locked_targets: set[int] = set()
        for defender in torch.nonzero(locked).flatten().tolist():
            modified_mask[defender] = False
            old = int(self.previous[defender])
            if previous_valid[defender]:
                modified_mask[defender, old] = True
                modified_scores[defender, old] = -cost[defender, old]
                locked_targets.add(old)
            else:
                modified_mask[defender, threats + defender] = True
                modified_scores[defender, threats + defender] = -self.config.dummy_cost
        for target in locked_targets:
            modified_mask[~locked, target] = False
        result = hard_project(modified_scores, modified_mask, threats)
        elapsed = max(step - self.last_step, 1)
        changed = result.targets != self.previous
        executable_real = result.targets >= 0
        self.dwell = torch.where(
            changed,
            torch.zeros_like(self.dwell),
            self.dwell + elapsed,
        )
        self.previous = torch.where(
            executable_real,
            result.targets,
            torch.where(locked, self.previous, result.targets),
        )
        self.last_step = step
        return result
