#!/usr/bin/env python
"""Aggregate the complete Stage 2.7 fixed-team five-seed experiment matrix."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.evaluation.statistics import (
    descriptive_statistics,
    paired_statistics,
)

FREEZE_ROOT = Path("outputs/stage27")
METRICS = (
    "interception_rate",
    "penetrations",
    "collisions",
    "deterministic_policy_return",
    "minimum_defender_defender_separation",
    "boundary_violations",
    "total_distance_traveled",
    "mean_interception_time",
)
METHODS = {
    "ippo_scratch": "stage27_ippo_fixed_scratch_seed{seed}__best_mission",
    "ippo_phaseb_full": "stage27_ippo_fixed_phaseb_full_seed{seed}__best_mission",
    "mappo_scratch": "stage27_mappo_fixed_scratch_seed{seed}__best_mission",
    "mappo_full_transfer": ("stage27_mappo_fixed_full_transfer_seed{seed}__best_mission"),
    "mappo_actor_only": "stage27_mappo_fixed_actor_only_seed{seed}__best_mission",
}
RUNS = {
    "ippo_scratch": "stage27_ippo_fixed_scratch_seed{seed}",
    "ippo_phaseb_full": "stage27_ippo_fixed_phaseb_full_seed{seed}",
    "mappo_scratch": "stage27_mappo_fixed_scratch_seed{seed}",
    "mappo_full_transfer": "stage27_mappo_fixed_full_transfer_seed{seed}",
    "mappo_actor_only": "stage27_mappo_fixed_actor_only_seed{seed}",
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _load_freeze_rows() -> list[dict[str, str]]:
    paths = (
        FREEZE_ROOT / "fixed_team_freeze_seed0_comparison/paired_episode_metrics.csv",
        FREEZE_ROOT / "fixed_team_freeze_ippo_seeds1_4/paired_episode_metrics.csv",
        FREEZE_ROOT / "fixed_team_freeze_primary_seeds1_4/paired_episode_metrics.csv",
    )
    return [row for path in paths for row in _read(path)]


def _seed_summary(rows: list[dict[str, str]]) -> dict[str, float]:
    return {metric: float(np.mean([float(row[metric]) for row in rows])) for metric in METRICS}


def _best_validation(run_name: str) -> dict[str, float | int]:
    rows = _read(Path("runs") / run_name / "evaluation_metrics.csv")
    best = max(rows, key=lambda row: float(row["mission_score"]))
    return {
        "global_step": int(best["global_step"]),
        "interception_rate": float(best["mean_interception_rate"]),
        "mission_score": float(best["mission_score"]),
    }


def main() -> int:
    """Write machine-readable hierarchical summaries and paired comparisons."""
    all_rows = _load_freeze_rows()
    random_rows = {int(row["episode_seed"]): row for row in all_rows if row["policy"] == "random"}
    if len(random_rows) != 60:
        raise ValueError(f"expected 60 sealed random episodes, got {len(random_rows)}")

    selected: dict[str, dict[int, list[dict[str, str]]]] = {}
    seed_summaries: dict[str, dict[int, dict[str, float]]] = {}
    validation_to_test: dict[str, dict[int, dict[str, float | int]]] = {}
    paired_vs_random: dict[str, dict[int, dict[str, float]]] = {}
    for method, pattern in METHODS.items():
        selected[method] = {}
        seed_summaries[method] = {}
        validation_to_test[method] = {}
        paired_vs_random[method] = {}
        for training_seed in range(5):
            policy = pattern.format(seed=training_seed)
            rows = [row for row in all_rows if row["policy"] == policy]
            if len(rows) != 60:
                raise ValueError(
                    f"expected 60 rows for {method} seed {training_seed}, got {len(rows)}"
                )
            selected[method][training_seed] = rows
            summary = _seed_summary(rows)
            seed_summaries[method][training_seed] = summary
            ordered = sorted(rows, key=lambda row: int(row["episode_seed"]))
            reference = [
                float(random_rows[int(row["episode_seed"])]["interception_rate"]) for row in ordered
            ]
            paired_vs_random[method][training_seed] = paired_statistics(
                reference,
                [float(row["interception_rate"]) for row in ordered],
                seed=27 + training_seed,
            )
            validation = _best_validation(RUNS[method].format(seed=training_seed))
            validation_to_test[method][training_seed] = {
                **validation,
                "freeze_test_interception_rate": summary["interception_rate"],
                "validation_minus_test_interception_rate": (
                    float(validation["interception_rate"]) - summary["interception_rate"]
                ),
            }

    across_training_seeds = {
        method: {
            metric: descriptive_statistics(
                [by_seed[seed][metric] for seed in range(5)],
                seed=27,
            )
            for metric in METRICS
        }
        for method, by_seed in seed_summaries.items()
    }

    scenario_level_vs_random: dict[str, dict[str, float]] = {}
    for method, by_seed in selected.items():
        policy_means: list[float] = []
        reference: list[float] = []
        for episode_seed in sorted(random_rows):
            policy_means.append(
                float(
                    np.mean(
                        [
                            float(
                                next(
                                    row["interception_rate"]
                                    for row in by_seed[training_seed]
                                    if int(row["episode_seed"]) == episode_seed
                                )
                            )
                            for training_seed in range(5)
                        ]
                    )
                )
            )
            reference.append(float(random_rows[episode_seed]["interception_rate"]))
        scenario_level_vs_random[method] = paired_statistics(reference, policy_means, seed=27)

    comparisons = {
        "ippo_phaseb_full_minus_ippo_scratch": (
            "ippo_scratch",
            "ippo_phaseb_full",
        ),
        "mappo_full_transfer_minus_mappo_scratch": (
            "mappo_scratch",
            "mappo_full_transfer",
        ),
        "mappo_actor_only_minus_mappo_scratch": (
            "mappo_scratch",
            "mappo_actor_only",
        ),
        "mappo_full_transfer_minus_actor_only": (
            "mappo_actor_only",
            "mappo_full_transfer",
        ),
    }
    training_seed_paired_effects = {
        name: {
            metric: paired_statistics(
                [seed_summaries[reference][seed][metric] for seed in range(5)],
                [seed_summaries[comparison][seed][metric] for seed in range(5)],
                seed=27,
            )
            for metric in METRICS
        }
        for name, (reference, comparison) in comparisons.items()
    }

    result: dict[str, Any] = {
        "partition": {
            "name": "fixed_team_freeze_test_seeds",
            "episode_seeds": sorted(random_rows),
            "used_for_checkpoint_selection": False,
        },
        "method_seed_summaries": seed_summaries,
        "across_training_seed_summaries": across_training_seeds,
        "paired_vs_random_by_training_seed": paired_vs_random,
        "scenario_level_paired_five_seed_mean_vs_random": scenario_level_vs_random,
        "training_seed_paired_effects": training_seed_paired_effects,
        "validation_to_freeze_test": validation_to_test,
    }
    destination = FREEZE_ROOT / "fixed_team_primary_statistics.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
