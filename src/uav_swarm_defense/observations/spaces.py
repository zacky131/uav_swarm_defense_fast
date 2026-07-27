"""Structured observation and centralized-state spaces."""

from __future__ import annotations

import numpy as np
from gymnasium import spaces

from uav_swarm_defense.config.models import EnvironmentConfig

EGO_DIM = 14
DEFENDER_ENTITY_DIM = 12
ATTACKER_ENTITY_DIM = 14
SUMMARY_DIM = 6
DEFENDER_STATE_DIM = 10
ATTACKER_STATE_DIM = 10
GLOBAL_DIM = 8


def make_observation_space(config: EnvironmentConfig) -> spaces.Dict:
    """Build the fixed structured local observation space."""
    d, a = config.defenders.max_count, config.attackers.max_count

    def box(shape):
        return spaces.Box(-1.0, 1.0, shape=shape, dtype=np.float32)

    return spaces.Dict(
        {
            "ego": box((EGO_DIM,)),
            "defenders": box((d, DEFENDER_ENTITY_DIM)),
            "defender_mask": spaces.MultiBinary(d),
            "attackers": box((a, ATTACKER_ENTITY_DIM)),
            "attacker_mask": spaces.MultiBinary(a),
            "target_action_mask": spaces.MultiBinary(a + 1),
            "base_summary": box((SUMMARY_DIM,)),
        }
    )


def centralized_state_size(config: EnvironmentConfig) -> int:
    """Return the flat deterministic centralized-state dimension."""
    return (
        config.defenders.max_count * DEFENDER_STATE_DIM
        + config.attackers.max_count * ATTACKER_STATE_DIM
        + GLOBAL_DIM
    )
