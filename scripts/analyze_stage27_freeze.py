#!/usr/bin/env python
"""Create reproducible hierarchical statistics for the Stage 2.7 freeze."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.evaluation.statistics import (
    descriptive_statistics,
    hierarchical_policy_summary,
    paired_statistics,
)


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _numeric_summary(rows: list[dict[str, str]], metric: str) -> dict[str, float]:
    return descriptive_statistics([float(row[metric]) for row in rows], resamples=10_000, seed=27)


def main() -> int:
    """Aggregate episodes within seed before comparing across training seeds."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        default="outputs/stage27/fixed_team_freeze_statistics.json",
    )
    args = parser.parse_args()
    seed0_rows = _read(
        Path("outputs/stage27/fixed_team_freeze_seed0_comparison/paired_episode_metrics.csv")
    )
    later_rows = _read(
        Path("outputs/stage27/fixed_team_freeze_ippo_seeds1_4/paired_episode_metrics.csv")
    )
    random_rows = {int(row["episode_seed"]): row for row in seed0_rows if row["policy"] == "random"}
    policy_names = {
        0: "stage27_ippo_fixed_phaseb_full_seed0__best_mission",
        1: "stage27_ippo_fixed_phaseb_full_seed1__best_mission",
        2: "stage27_ippo_fixed_phaseb_full_seed2__best_mission",
        3: "stage27_ippo_fixed_phaseb_full_seed3__best_mission",
        4: "stage27_ippo_fixed_phaseb_full_seed4__best_mission",
    }
    all_rows = seed0_rows + later_rows
    selected: dict[int, list[dict[str, str]]] = {}
    hierarchical_rows: list[dict[str, Any]] = []
    for training_seed, policy in policy_names.items():
        rows = [row for row in all_rows if row["policy"] == policy]
        if len(rows) != len(random_rows):
            raise ValueError(f"incomplete freeze rows for training seed {training_seed}")
        selected[training_seed] = rows
        hierarchical_rows.extend(
            {
                "policy": "ippo_phaseb_full",
                "training_seed": training_seed,
                "interception_rate": float(row["interception_rate"]),
            }
            for row in rows
        )
    metrics = (
        "interception_rate",
        "penetrations",
        "collisions",
        "deterministic_policy_return",
        "minimum_defender_defender_separation",
        "boundary_violations",
        "total_distance_traveled",
        "mean_interception_time",
    )
    seed_summaries: dict[int, dict[str, float]] = {}
    paired_by_seed: dict[int, dict[str, float]] = {}
    for training_seed, rows in selected.items():
        seed_summaries[training_seed] = {
            metric: float(np.mean([float(row[metric]) for row in rows])) for metric in metrics
        }
        ordered = sorted(rows, key=lambda row: int(row["episode_seed"]))
        reference = [
            float(random_rows[int(row["episode_seed"])]["interception_rate"]) for row in ordered
        ]
        paired_by_seed[training_seed] = paired_statistics(
            reference,
            [float(row["interception_rate"]) for row in ordered],
            resamples=10_000,
            seed=training_seed + 27,
        )
    across_seed_metrics = {
        metric: descriptive_statistics(
            [summary[metric] for summary in seed_summaries.values()],
            resamples=10_000,
            seed=27,
        )
        for metric in metrics
    }
    scenario_policy_means: list[float] = []
    scenario_random: list[float] = []
    for episode_seed in sorted(random_rows):
        scenario_policy_means.append(
            float(
                np.mean(
                    [
                        float(
                            next(
                                row["interception_rate"]
                                for row in rows
                                if int(row["episode_seed"]) == episode_seed
                            )
                        )
                        for rows in selected.values()
                    ]
                )
            )
        )
        scenario_random.append(float(random_rows[episode_seed]["interception_rate"]))
    validation_gaps = {}
    for training_seed in selected:
        evaluations = _read(
            Path(f"runs/stage27_ippo_fixed_phaseb_full_seed{training_seed}/evaluation_metrics.csv")
        )
        best = max(evaluations, key=lambda row: float(row["mission_score"]))
        validation_gaps[training_seed] = {
            "best_validation_step": int(best["global_step"]),
            "best_validation_interception": float(best["mean_interception_rate"]),
            "freeze_test_interception": seed_summaries[training_seed]["interception_rate"],
            "validation_minus_test": float(best["mean_interception_rate"])
            - seed_summaries[training_seed]["interception_rate"],
        }
    result = {
        "hierarchical_interception": hierarchical_policy_summary(
            hierarchical_rows,
            "interception_rate",
            resamples=10_000,
            seed=27,
        ),
        "seed_summaries": seed_summaries,
        "across_training_seed_metrics": across_seed_metrics,
        "paired_vs_random_by_training_seed": paired_by_seed,
        "scenario_level_paired_mean_policy_vs_random": paired_statistics(
            scenario_random,
            scenario_policy_means,
            resamples=10_000,
            seed=27,
        ),
        "validation_to_freeze_test": validation_gaps,
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
