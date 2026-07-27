"""Reachability-and-urgency greedy baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_swarm_defense.graph.reachability import reachability_margin
from uav_swarm_defense.policies.base import TargetPolicy


class ReachabilityGreedyPolicy(TargetPolicy):
    """Balance urgency, feasibility, distance, and current assignment conflicts."""

    def select_targets(self, env: Any) -> np.ndarray:
        """Choose each defender's highest scoring detected attacker."""
        state, config = env._state, env.config
        penetration, _intercept, rho = reachability_margin(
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
        distance = np.linalg.norm(
            state.attackers.positions[None, :, :] - state.defenders.positions[:, None, :],
            axis=-1,
        )
        conflicts = np.bincount(
            state.defenders.assigned_target[state.defenders.assigned_target >= 0],
            minlength=config.attackers.max_count,
        )
        score = (
            2.0 * (1 - penetration[None, :] / config.graph.max_time)
            + np.clip(rho / config.graph.max_time, -1, 1)
            - distance / 150.0
            - 0.25 * conflicts[None, :]
        )
        score = np.where(env._last_sensing.visibility, score, -np.inf)
        targets = np.argmax(score, axis=1).astype(np.int32)
        targets[~np.isfinite(np.max(score, axis=1))] = -1
        return targets
