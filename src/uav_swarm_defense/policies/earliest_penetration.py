"""Earliest projected penetration baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_swarm_defense.graph.reachability import estimate_time_to_penetration
from uav_swarm_defense.policies.base import TargetPolicy


class EarliestPenetrationPolicy(TargetPolicy):
    """Assign visible threats by urgency while spreading duplicate choices."""

    def select_targets(self, env: Any) -> np.ndarray:
        """Greedily assign the earliest penetration targets without avoidable conflicts."""
        state, config = env._state, env.config
        penetration = estimate_time_to_penetration(
            state.attackers.positions,
            state.attackers.velocities,
            config.arena.defense_line_x,
            config.graph.max_time,
        )
        targets = np.full(config.defenders.max_count, -1, np.int32)
        claimed: set[int] = set()
        for defender in range(config.defenders.max_count):
            visible = np.flatnonzero(env._last_sensing.visibility[defender])
            if visible.size:
                order = visible[np.argsort(penetration[visible], kind="stable")]
                target = next((int(x) for x in order if int(x) not in claimed), int(order[0]))
                targets[defender] = target
                claimed.add(target)
        return targets
