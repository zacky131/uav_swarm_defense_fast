"""Deterministic scenario export."""

from __future__ import annotations

from typing import Any

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv


def generate_scenario(config: EnvironmentConfig, seed: int) -> dict[str, Any]:
    """Reset once and export an algorithm-independent scenario definition."""
    env = UAVSwarmDefenseParallelEnv(config)
    env.reset(seed=seed)
    result = env.export_scenario()
    env.close()
    return result
