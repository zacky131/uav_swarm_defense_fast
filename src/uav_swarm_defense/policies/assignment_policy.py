"""Hungarian heuristic assignment baseline."""

from __future__ import annotations

from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment

from uav_swarm_defense.graph.reachability import reachability_margin
from uav_swarm_defense.policies.base import TargetPolicy


class AssignmentPolicy(TargetPolicy):
    """Assign defenders to attackers using a heuristic, not differential-game optimality."""

    def select_targets(self, env: Any) -> np.ndarray:
        """Solve a padded linear assignment over visible active entities."""
        state, config = env._state, env.config
        defender_indexes = np.flatnonzero(state.defenders.active_mask)
        attacker_indexes = np.flatnonzero(state.attackers.active_mask)
        targets = np.full(config.defenders.max_count, -1, np.int32)
        if not defender_indexes.size or not attacker_indexes.size:
            return targets
        penetration, intercept, rho = reachability_margin(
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
        cost = (
            intercept[np.ix_(defender_indexes, attacker_indexes)]
            + penetration[attacker_indexes][None, :]
            - rho[np.ix_(defender_indexes, attacker_indexes)]
        )
        visibility = env._last_sensing.visibility[np.ix_(defender_indexes, attacker_indexes)]
        cost = np.where(visibility, cost, config.graph.max_time * 10)
        rows, columns = linear_sum_assignment(cost)
        for row, column in zip(rows, columns, strict=True):
            if visibility[row, column]:
                targets[defender_indexes[row]] = attacker_indexes[column]
        return targets
