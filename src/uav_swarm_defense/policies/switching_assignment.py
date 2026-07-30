"""Switching-aware receding-horizon Hungarian assignment."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from uav_swarm_defense.graph.reachability import reachability_margin
from uav_swarm_defense.policies.base import TargetPolicy


class SwitchingAwareAssignmentPolicy(TargetPolicy):
    """Penalize assignment churn and close-defender collision exposure."""

    def __init__(
        self,
        intercept_weight: float = 1.0,
        penetration_weight: float = 0.5,
        switching_weight: float = 2.0,
        collision_weight: float = 1.0,
    ) -> None:
        self.intercept_weight = intercept_weight
        self.penetration_weight = penetration_weight
        self.switching_weight = switching_weight
        self.collision_weight = collision_weight

    def select_targets(self, env: Any) -> np.ndarray:
        """Solve a stable-slot assignment from current state and visibility."""
        state, config = env._state, env.config
        defenders = np.flatnonzero(state.defenders.active_mask & state.defenders.alive_mask)
        attackers = np.flatnonzero(state.attackers.active_mask)
        result = np.full(config.defenders.max_count, -1, np.int32)
        if defenders.size == 0 or attackers.size == 0:
            return result
        penetration, intercept, _rho = reachability_margin(
            state.defenders.positions,
            state.defenders.headings,
            state.defenders.active_mask,
            state.defenders.energy,
            state.attackers.positions,
            state.attackers.velocities,
            config.arena.defense_line_x,
            config.defenders.max_speed,
            config.defenders.capture_radius,
            config.defenders.max_turn_rate,
            config.graph.turn_delay_weight,
            config.graph.max_time,
        )
        old = state.defenders.assigned_target[defenders, None]
        switch = (old >= 0) & (old != attackers[None, :])
        defender_positions = state.defenders.positions[defenders]
        pair_distance = np.linalg.norm(
            defender_positions[:, None, :] - defender_positions[None, :, :],
            axis=-1,
        )
        np.fill_diagonal(pair_distance, np.inf)
        proximity = np.exp(
            -pair_distance.min(axis=1) / max(4 * config.defenders.collision_radius, 1e-6)
        )
        cost = (
            self.intercept_weight * intercept[np.ix_(defenders, attackers)]
            + self.penetration_weight * penetration[attackers][None, :]
            + self.switching_weight * switch
            + self.collision_weight * proximity[:, None]
        )
        visibility = env._last_sensing.visibility[np.ix_(defenders, attackers)]
        cost = np.where(visibility, cost, config.graph.max_time * 10)
        rows, columns = linear_sum_assignment(cost)
        for row, column in zip(rows, columns, strict=True):
            if visibility[row, column]:
                result[defenders[row]] = attackers[column]
        return result
