"""Paired-seed comparison across heuristics and learned checkpoints."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.rollout import run_episode
from uav_swarm_defense.policies.base import create_policy


def compare_policies(
    config: EnvironmentConfig,
    seeds: list[int],
    heuristics: list[str],
    checkpoints: list[str],
    output: str | Path,
    device: torch.device,
) -> list[dict[str, Any]]:
    """Evaluate every policy on the exact same scenario seeds."""
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    aliases = {"assignment_policy": "assignment"}
    for name in heuristics:
        policy = create_policy(aliases.get(name, name))
        env = UAVSwarmDefenseParallelEnv(config)
        for seed in seeds:
            metrics, _trajectory = run_episode(env, policy, seed)
            rows.append(
                {
                    "policy": name,
                    "episode_seed": seed,
                    "interception_rate": metrics["interception_rate"],
                    "penetrations": metrics["penetrations"],
                    "perfect_defense": metrics["perfect_defense"],
                }
            )
        env.close()
    for checkpoint in checkpoints:
        checkpoint_target = target / ("checkpoint_" + Path(checkpoint).stem)
        checkpoint_rows, _summary = evaluate_checkpoint(
            checkpoint, config, seeds, checkpoint_target, device
        )
        label = f"{Path(checkpoint).parent.parent.name}:{Path(checkpoint).stem}"
        rows.extend(
            {
                "policy": label,
                "episode_seed": row["episode_seed"],
                "interception_rate": row["interception_rate"],
                "penetrations": row["penetrations"],
                "perfect_defense": row["perfect_defense"],
            }
            for row in checkpoint_rows
        )
    with (target / "paired_episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    for policy_name in sorted({str(row["policy"]) for row in rows}):
        selected = [row for row in rows if row["policy"] == policy_name]
        summaries.append(
            {
                "policy": policy_name,
                "mean_interception_rate": float(
                    np.mean([row["interception_rate"] for row in selected])
                ),
                "mean_penetrations": float(np.mean([row["penetrations"] for row in selected])),
                "perfect_defense_rate": float(
                    np.mean([row["perfect_defense"] for row in selected])
                ),
            }
        )
    (target / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summaries
