"""Summarize three-seed Stage 4B validation without opening sealed data."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from uav_swarm_defense.evaluation.hierarchy_statistics import (
    descriptive_statistics,
    paired_differences,
)


def _episode_rates(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    seeds = np.asarray([int(row["episode_seed"]) for row in rows], np.int64)
    rates = np.asarray([float(row["interception_rate"]) for row in rows])
    return seeds, rates


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison", action="append", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite statistics: {output}")
    baseline_training_seed: list[float] = []
    candidate_training_seed: list[float] = []
    scenario_differences: list[float] = []
    training_seed_differences: list[float] = []
    for raw in args.comparison:
        directory = Path(raw)
        baseline_seeds, baseline = _episode_rates(directory / "h0" / "episode_metrics.csv")
        candidate_seeds, candidate = _episode_rates(directory / "ppo" / "episode_metrics.csv")
        if not np.array_equal(baseline_seeds, candidate_seeds):
            raise ValueError(f"scenario pairing mismatch in {directory}")
        baseline_training_seed.append(float(baseline.mean()))
        candidate_training_seed.append(float(candidate.mean()))
        differences = paired_differences(baseline, candidate)
        scenario_differences.extend(float(value) for value in differences)
        training_seed_differences.append(float(differences.mean()))
    baseline_array = np.asarray(baseline_training_seed)
    candidate_array = np.asarray(candidate_training_seed)
    result = {
        "scientific_scope": "three-seed validation diagnostic; not five-seed primary",
        "sealed_test_opened": False,
        "training_seed_baseline_values": baseline_training_seed,
        "training_seed_candidate_values": candidate_training_seed,
        "baseline_training_seed_statistics": descriptive_statistics(baseline_array).to_dict(),
        "candidate_training_seed_statistics": descriptive_statistics(candidate_array).to_dict(),
        "paired_training_seed_differences": training_seed_differences,
        "paired_training_seed_difference_statistics": descriptive_statistics(
            np.asarray(training_seed_differences)
        ).to_dict(),
        "paired_scenario_difference_statistics": descriptive_statistics(
            np.asarray(scenario_differences)
        ).to_dict(),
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
