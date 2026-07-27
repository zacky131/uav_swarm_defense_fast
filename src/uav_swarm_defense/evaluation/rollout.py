"""Deterministic policy rollout utilities."""

from __future__ import annotations

from typing import Any

import numpy as np

from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.policies.base import Policy


def run_episode(
    env: UAVSwarmDefenseParallelEnv,
    policy: Policy,
    seed: int,
    capture_trajectory: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Run one complete episode and return metrics plus optional trajectory records."""
    observations, _ = env.reset(seed=seed)
    rng = np.random.default_rng(np.random.SeedSequence(seed).spawn(1)[0])
    trajectory: list[dict[str, Any]] = []
    while env.agents:
        actions = policy.act(env, observations, rng)
        observations, _, _, _, _ = env.step(actions)
        if capture_trajectory:
            trajectory.append(
                {
                    "step": env._state.current_step,
                    "time": env._state.simulation_time,
                    "defender_positions": env._state.defenders.positions.tolist(),
                    "attacker_positions": env._state.attackers.positions.tolist(),
                    "attacker_active": env._state.attackers.active_mask.tolist(),
                }
            )
    metrics = env.get_metrics()
    metrics["episode_seed"] = seed
    return metrics, trajectory
