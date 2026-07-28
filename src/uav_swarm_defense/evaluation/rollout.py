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
    episode_return = 0.0
    while env.agents:
        actions = policy.act(env, observations, rng)
        observations, rewards, _, _, _ = env.step(actions)
        episode_return += float(np.mean(list(rewards.values())))
        if capture_trajectory:
            trajectory.append(env.trajectory_state())
    metrics = env.get_metrics()
    metrics["episode_seed"] = seed
    metrics["deterministic_policy_return"] = episode_return
    return metrics, trajectory
