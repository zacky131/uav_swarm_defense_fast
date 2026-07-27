"""Seeded valid random policy."""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_swarm_defense.policies.base import pack_action


class RandomPolicy:
    """Sample motions and valid current target slots from a supplied RNG."""

    def act(
        self, env: Any, observations: dict[str, Any], rng: np.random.Generator
    ) -> dict[str, Any]:
        """Return reproducible actions without using Gymnasium's global RNG."""
        del observations
        active_targets = np.flatnonzero(env._state.attackers.active_mask)
        result: dict[str, Any] = {}
        for agent in env.agents:
            motion = rng.uniform(-1.0, 1.0, 2).astype(np.float32)
            target = int(rng.choice(active_targets)) if active_targets.size else -1
            result[agent] = pack_action(env, motion, target)
        return result
