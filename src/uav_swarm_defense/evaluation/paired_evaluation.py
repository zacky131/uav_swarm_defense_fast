"""Paired-seed comparison across heuristics and learned checkpoints."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.evaluation.rollout import run_episode
from uav_swarm_defense.evaluation.statistics import descriptive_statistics
from uav_swarm_defense.policies.base import create_policy


def checkpoint_output_identifier(checkpoint: str | Path) -> str:
    """Build a filesystem-safe run-and-checkpoint identifier."""
    path = Path(checkpoint)
    raw = f"{path.parent.parent.name}__{path.stem}"
    identifier = re.sub(r"[^A-Za-z0-9_.-]+", "_", raw).strip("._")
    if not identifier:
        raise ValueError(f"cannot derive an output identifier from {checkpoint!s}")
    return identifier


def _decode_csv_value(value: Any) -> Any:
    """Restore scalar and collection values loaded through ``csv.DictReader``."""
    if not isinstance(value, str):
        return value
    if value in {"True", "False"}:
        return value == "True"
    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        return value


def _normalize_episode_metric_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize checkpoint-evaluator rows to the paired-output schema."""
    normalized = {key: _decode_csv_value(value) for key, value in row.items()}
    aliases = {
        "collisions": "collision_count",
        "energy_consumption": "total_energy_consumed",
    }
    for paired_name, evaluator_name in aliases.items():
        if paired_name not in normalized and evaluator_name in normalized:
            normalized[paired_name] = normalized[evaluator_name]
    return normalized


def write_paired_policy_outputs(
    rows: list[dict[str, Any]],
    output: str | Path,
) -> list[dict[str, Any]]:
    """Write combined episode metrics and comparison summaries for evaluated policies."""
    if not rows:
        raise ValueError("cannot write an empty paired-policy comparison")
    rows = [_normalize_episode_metric_row(row) for row in rows]
    target = Path(output)
    target.mkdir(parents=True, exist_ok=True)
    fields = sorted(set().union(*(row.keys() for row in rows)))
    with (target / "paired_episode_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    summaries = []
    random_by_seed = {
        int(row["episode_seed"]): float(row["interception_rate"])
        for row in rows
        if row["policy"] == "random"
    }
    for policy_name in sorted({str(row["policy"]) for row in rows}):
        selected = [row for row in rows if row["policy"] == policy_name]
        paired_differences = [
            float(row["interception_rate"]) - random_by_seed[int(row["episode_seed"])]
            for row in selected
            if int(row["episode_seed"]) in random_by_seed
        ]
        summaries.append(
            {
                "policy": policy_name,
                "interception_statistics": descriptive_statistics(
                    [float(row["interception_rate"]) for row in selected],
                    resamples=2_000,
                ),
                "mean_interception_rate": float(
                    np.mean([row["interception_rate"] for row in selected])
                ),
                "mean_penetrations": float(np.mean([row["penetrations"] for row in selected])),
                "perfect_defense_rate": float(
                    np.mean([row["perfect_defense"] for row in selected])
                ),
                "mean_collisions": float(np.mean([row["collisions"] for row in selected])),
                "mean_unique_collision_events": float(
                    np.mean([row["unique_collision_events"] for row in selected])
                ),
                "mean_collision_pair_steps": float(
                    np.mean([row["collision_pair_steps"] for row in selected])
                ),
                "mean_collision_contact_time_seconds": float(
                    np.mean([row["collision_contact_time_seconds"] for row in selected])
                ),
                "episodes_with_collision_rate": float(
                    np.mean([row["episodes_with_collision"] for row in selected])
                ),
                "mean_collision_contact_fraction": float(
                    np.mean([row["collision_contact_fraction"] for row in selected])
                ),
                "mean_boundary_entry_events": float(
                    np.mean([row["boundary_entry_events"] for row in selected])
                ),
                "mean_boundary_violation_steps": float(
                    np.mean([row["boundary_violation_steps"] for row in selected])
                ),
                "mean_boundary_contact_time_seconds": float(
                    np.mean([row["boundary_contact_time_seconds"] for row in selected])
                ),
                "mean_boundary_contact_fraction": float(
                    np.mean([row["boundary_contact_fraction"] for row in selected])
                ),
                "mean_energy_consumption": float(
                    np.mean([row["energy_consumption"] for row in selected])
                ),
                "mean_deterministic_policy_return": float(
                    np.mean([row["deterministic_policy_return"] for row in selected])
                ),
                "mean_minimum_defender_separation": float(
                    np.mean([row["minimum_defender_defender_separation"] for row in selected])
                ),
                "mean_boundary_violations": float(
                    np.mean([row["boundary_violations"] for row in selected])
                ),
                "mean_energy_exhaustion_events": float(
                    np.mean([row["energy_exhaustion_events"] for row in selected])
                ),
                "mean_total_distance_traveled": float(
                    np.mean([row["total_distance_traveled"] for row in selected])
                ),
                "mean_interception_time": float(
                    np.mean([row["mean_interception_time"] for row in selected])
                ),
                "mean_target_conflicts": float(
                    np.mean([row["target_assignment_conflicts"] for row in selected])
                ),
                "mean_target_switches": float(
                    np.mean([row["target_switch_count"] for row in selected])
                ),
                "mean_redundant_pursuit_time": float(
                    np.mean([row["redundant_pursuit_time"] for row in selected])
                ),
                "mean_support_events": float(
                    np.mean([sum(row["support_events_by_defender"]) for row in selected])
                ),
                "mean_coalition_captures": float(
                    np.mean([row["coalition_capture_count"] for row in selected])
                ),
                "mean_paired_interception_difference_vs_random": (
                    float(np.mean(paired_differences)) if paired_differences else None
                ),
            }
        )
    (target / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8"
    )
    return summaries


def compare_policies(
    config: EnvironmentConfig,
    seeds: list[int],
    heuristics: list[str],
    checkpoints: list[str],
    output: str | Path,
    device: torch.device,
    *,
    allow_oracle_diagnostic: bool = False,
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
                    **metrics,
                    "collisions": metrics["collision_count"],
                    "energy_consumption": metrics["total_energy_consumed"],
                }
            )
        env.close()
    checkpoint_identifiers = [
        checkpoint_output_identifier(checkpoint) for checkpoint in checkpoints
    ]
    if len(set(checkpoint_identifiers)) != len(checkpoint_identifiers):
        raise ValueError("checkpoint paths resolve to duplicate output identifiers")
    for checkpoint, identifier in zip(checkpoints, checkpoint_identifiers, strict=True):
        checkpoint_target = target / identifier
        checkpoint_rows, _summary = evaluate_checkpoint(
            checkpoint,
            config,
            seeds,
            checkpoint_target,
            device,
            allow_oracle_diagnostic=allow_oracle_diagnostic,
        )
        label = identifier
        rows.extend(
            {
                "policy": label,
                **row,
                "collisions": row["collision_count"],
                "energy_consumption": row["total_energy_consumed"],
            }
            for row in checkpoint_rows
        )
    return write_paired_policy_outputs(rows, target)
