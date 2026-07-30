"""Aggregate frozen Stage 4 OOD results across five training seeds."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.evaluation.hierarchy_statistics import (
    descriptive_statistics,
    paired_differences,
)

METRICS = (
    "mean_interception_rate",
    "mean_interception_per_active_defender",
    "mean_energy_per_interception",
    "mean_active_defender_time",
    "mean_reserve_usage_time",
    "mean_uncovered_threat_time",
)


def _episodes(path: Path, metric: str) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seeds = np.asarray([int(row["episode_seed"]) for row in rows], np.int64)
    values = np.asarray([float(row[metric]) for row in rows])
    return seeds, values


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite Stage 4.6 statistics: {output}")
    summaries: list[list[dict[str, Any]]] = []
    for raw in args.run:
        summary = json.loads((Path(raw) / "comparison_summary.json").read_text(encoding="utf-8"))
        summaries.append(summary)
    cases = [str(row["case"]) for row in summaries[0]]
    if any([str(row["case"]) for row in summary] != cases for summary in summaries):
        raise ValueError("Stage 4.6 case ordering differs across training seeds")
    case_statistics: dict[str, Any] = {}
    for case_index, case in enumerate(cases):
        case_statistics[case] = {
            metric: descriptive_statistics(
                np.asarray([float(summary[case_index][metric]) for summary in summaries])
            ).to_dict()
            for metric in METRICS
        }
        case_statistics[case]["training_seed_values"] = {
            metric: [float(summary[case_index][metric]) for summary in summaries]
            for metric in METRICS
        }
    paired_failure_effects: dict[str, Any] = {}
    for prefix in ("one_failure", "two_failures"):
        training_effects: list[float] = []
        scenario_effects: list[float] = []
        for raw in args.run:
            directory = Path(raw)
            baseline_seeds, baseline = _episodes(
                directory / f"{prefix}_h0" / "episode_metrics.csv",
                "interception_rate",
            )
            candidate_seeds, candidate = _episodes(
                directory / f"{prefix}_switching" / "episode_metrics.csv",
                "interception_rate",
            )
            if not np.array_equal(baseline_seeds, candidate_seeds):
                raise ValueError(f"{prefix} scenario seeds are not paired")
            differences = paired_differences(baseline, candidate)
            training_effects.append(float(differences.mean()))
            scenario_effects.extend(float(value) for value in differences)
        paired_failure_effects[prefix] = {
            "direction": "switching_minus_h0",
            "training_seed_values": training_effects,
            "training_seed_statistics": descriptive_statistics(
                np.asarray(training_effects)
            ).to_dict(),
            "paired_scenario_statistics": descriptive_statistics(
                np.asarray(scenario_effects)
            ).to_dict(),
        }
    result = {
        "partition": "stage4_ood_test_seeds",
        "frozen_method": "Stage 4 reward-low D-A H0",
        "training_seed_count": len(args.run),
        "scenario_count_per_case_per_training_seed": 100,
        "stage4b_selection_use": False,
        "case_statistics": case_statistics,
        "paired_failure_effects": paired_failure_effects,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
