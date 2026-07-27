"""Environment throughput benchmark."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.policies.random_policy import RandomPolicy


def benchmark_environment(config: EnvironmentConfig, steps: int, seed: int) -> dict[str, Any]:
    """Measure headless step throughput, average latency, p95 latency, and memory."""
    env = UAVSwarmDefenseParallelEnv(config)
    policy = RandomPolicy()
    rng = np.random.default_rng(seed)
    observations, _ = env.reset(seed=seed)
    latencies = np.empty(steps, np.float64)
    start = time.perf_counter()
    for index in range(steps):
        if not env.agents:
            observations, _ = env.reset(seed=seed + index + 1)
        actions = policy.act(env, observations, rng)
        step_start = time.perf_counter()
        observations, _, _, _, _ = env.step(actions)
        latencies[index] = time.perf_counter() - step_start
    wall = time.perf_counter() - start
    result: dict[str, Any] = {
        "total_steps": steps,
        "wall_clock_seconds": wall,
        "steps_per_second": steps / wall,
        "average_step_latency_ms": float(np.mean(latencies) * 1000),
        "p95_step_latency_ms": float(np.percentile(latencies, 95) * 1000),
        "max_defenders": config.defenders.max_count,
        "max_attackers": config.attackers.max_count,
        "scenario": config.scenario.name,
    }
    try:
        import psutil

        result["resident_memory_mb"] = psutil.Process().memory_info().rss / (1024**2)
    except ImportError:
        result["resident_memory_mb"] = None
    env.close()
    return result
