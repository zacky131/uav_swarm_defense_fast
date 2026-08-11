"""Stable Gymnasium action spaces."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from uav_swarm_defense.config.models import EnvironmentConfig


def make_action_space(config: EnvironmentConfig) -> spaces.Space:
    """Build the per-defender action space once at environment construction."""
    motion = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
    if config.action.profile == "motion":
        return motion
    action_spaces: dict[str, spaces.Space] = {
        "motion": motion,
        "deployment": spaces.Discrete(3),
        "target": spaces.Discrete(config.attackers.max_count + 1),
    }
    if config.action.profile == "hierarchical":
        action_spaces["role"] = spaces.Discrete(4)
    return spaces.Dict(action_spaces)
