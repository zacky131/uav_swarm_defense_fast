"""Nearest detected attacker baseline."""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_swarm_defense.policies.base import TargetPolicy


class NearestAttackerPolicy(TargetPolicy):
    """Pursue each defender's nearest currently detected attacker."""

    def select_targets(self, env: Any) -> np.ndarray:
        """Choose stable slots independently using the physical sensing mask."""
        state = env._state
        relative = state.attackers.positions[None, :, :] - state.defenders.positions[:, None, :]
        distance = np.linalg.norm(relative, axis=-1)
        visible = env._last_sensing.visibility
        distance = np.where(visible, distance, np.inf)
        target = np.argmin(distance, axis=1).astype(np.int32)
        target[~np.isfinite(np.min(distance, axis=1))] = -1
        return target
