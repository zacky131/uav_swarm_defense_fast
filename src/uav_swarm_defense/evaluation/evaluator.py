"""Evaluation output writer."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.aggregations import aggregate_metrics
from uav_swarm_defense.evaluation.rollout import run_episode
from uav_swarm_defense.policies.base import Policy


def evaluate(
    config: EnvironmentConfig,
    policy: Policy,
    episodes: int,
    seed: int,
    output: str | Path,
    capture_trajectory: bool = False,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Evaluate a policy and save resolved config, CSV, JSON, and optional trajectories."""
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    config.save_resolved(target / "resolved_config.json")
    env = UAVSwarmDefenseParallelEnv(config)
    rows: list[dict[str, Any]] = []
    trajectories: list[list[dict[str, Any]]] = []
    for episode in range(episodes):
        metrics, trajectory = run_episode(env, policy, seed + episode, capture_trajectory)
        metrics["episode"] = episode
        rows.append(metrics)
        if capture_trajectory:
            trajectories.append(trajectory)
    aggregate = aggregate_metrics(rows)
    pd.DataFrame(rows).to_csv(target / "episode_metrics.csv", index=False)
    (target / "aggregate_metrics.json").write_text(
        json.dumps(aggregate, indent=2, sort_keys=True) + "\n"
    )
    if capture_trajectory:
        (target / "trajectories.json").write_text(json.dumps(trajectories) + "\n")
    env.close()
    return rows, aggregate
