#!/usr/bin/env python
"""Aggregate Stage 3 OOD episodes while preserving training-seed replicates."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.evaluation.statistics import descriptive_statistics

CONFIGS = (
    "ood_population_3d8a",
    "ood_population_5d16a",
    "ood_population_6d24a",
    "ood_population_8d40a",
    "ood_dynamics",
    "ood_attacker_strategies",
    "ood_sector_concentration",
    "ood_staggered_decoys_robustness",
)
LEARNED_METHODS = {
    "g5_reachability_topk": "stage3_reachability_topk_final_seed{seed}__best_mission",
    "g2_relation_distance": "stage3_relation_distance_final_seed{seed}__best_mission",
    "f0_ippo_phaseb": "stage27_ippo_fixed_phaseb_full_seed{seed}__best_mission",
}
METRICS = (
    "interception_rate",
    "penetrations",
    "perfect_defense",
    "mean_interception_time",
    "deterministic_policy_return",
    "unique_collision_events",
    "collision_pair_steps",
    "collision_contact_time_seconds",
    "collision_contact_fraction",
    "episodes_with_collision",
    "minimum_defender_defender_separation",
    "boundary_entry_events",
    "boundary_contact_time_seconds",
    "boundary_contact_fraction",
    "energy_exhaustion_events",
    "target_assignment_conflicts",
    "target_switch_count",
    "redundant_pursuit_time",
    "coalition_capture_count",
)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _number(value: str) -> float:
    if value == "True":
        return 1.0
    if value == "False":
        return 0.0
    return float(value)


def _means(rows: list[dict[str, str]]) -> dict[str, float]:
    return {metric: float(np.mean([_number(row[metric]) for row in rows])) for metric in METRICS}


def _learned_summary(
    rows: list[dict[str, str]],
    pattern: str,
    *,
    expected_episodes: int,
    statistic_seed: int,
) -> dict[str, Any] | None:
    by_seed: dict[int, dict[str, float]] = {}
    for training_seed in range(5):
        policy = pattern.format(seed=training_seed)
        selected = [row for row in rows if row["policy"] == policy]
        if not selected and training_seed == 0:
            return None
        if len(selected) != expected_episodes:
            raise ValueError(f"expected {expected_episodes} rows for {policy}, got {len(selected)}")
        by_seed[training_seed] = _means(selected)
    return {
        "training_seed_count": 5,
        "training_seed_means": by_seed,
        "across_training_seed_statistics": {
            metric: descriptive_statistics(
                [by_seed[seed][metric] for seed in sorted(by_seed)],
                seed=statistic_seed + index,
            )
            for index, metric in enumerate(METRICS)
        },
    }


def main() -> int:
    """Write a single auditable summary for every frozen OOD configuration."""
    expected_episodes = 100
    result: dict[str, Any] = {
        "partition": "stage3_ood_test_seeds",
        "episode_count_per_policy": expected_episodes,
        "fine_tuning": False,
        "configurations": {},
    }
    for config_index, config in enumerate(CONFIGS):
        source = Path("outputs/stage3/ood", config, "paired_episode_metrics.csv")
        rows = _read(source)
        methods: dict[str, Any] = {}
        for method_index, (method, pattern) in enumerate(LEARNED_METHODS.items()):
            summary = _learned_summary(
                rows,
                pattern,
                expected_episodes=expected_episodes,
                statistic_seed=700 + 100 * config_index + 20 * method_index,
            )
            methods[method] = (
                summary
                if summary is not None
                else {
                    "status": "structurally_unavailable",
                    "reason": "exact fixed-capacity flat observation layout differs",
                }
            )
        assignment_rows = [row for row in rows if row["policy"] == "assignment_policy"]
        if len(assignment_rows) != expected_episodes:
            raise ValueError(
                f"expected {expected_episodes} assignment rows for {config}, "
                f"got {len(assignment_rows)}"
            )
        methods["assignment_policy"] = {
            "scenario_count": expected_episodes,
            "scenario_means": _means(assignment_rows),
        }
        result["configurations"][config] = methods

    destination = Path("outputs/stage3/ood_summary.json")
    destination.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
