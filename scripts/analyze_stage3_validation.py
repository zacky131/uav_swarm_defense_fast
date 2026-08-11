#!/usr/bin/env python
"""Summarize validation-selected Stage 3 bridge checkpoints by training seed."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.evaluation.statistics import descriptive_statistics
from uav_swarm_defense.learning.checkpointing import load_checkpoint

METHODS = {
    "deepsets": (
        [
            "stage3_p1_deepsets_phaseb_seed0",
            *[f"stage3_deepsets_phaseb_seed{seed}" for seed in range(1, 5)],
        ]
    ),
    "relation_distance": (
        [
            "stage3_p1_relation_distance_phaseb_seed0",
            *[f"stage3_relation_distance_phaseb_seed{seed}" for seed in range(1, 5)],
        ]
    ),
    "reachability_m2": (
        [
            "stage3_p1_reachability_phaseb_seed0",
            *[f"stage3_reachability_phaseb_seed{seed}" for seed in range(1, 5)],
        ]
    ),
    "reachability_topk_m2": ([f"stage3_reachability_topk_phaseb_seed{seed}" for seed in range(5)]),
    "flat_graph_critic": ([f"stage3_flat_graph_critic_phaseb_seed{seed}" for seed in range(3)]),
    "reachability_graph_critic": (
        [f"stage3_reachability_graph_critic_phaseb_seed{seed}" for seed in range(3)]
    ),
}
METRICS = (
    "mean_interception_rate",
    "mean_unique_collision_events",
    "mean_collision_contact_fraction",
    "mean_boundary_entry_events",
    "mean_boundary_contact_fraction",
    "mean_deterministic_policy_return",
)


def _selected_row(run_name: str) -> dict[str, Any]:
    checkpoint = load_checkpoint(Path("runs", run_name, "checkpoints", "best_mission.pt"))
    step = int(checkpoint["global_step"])
    with Path("runs", run_name, "evaluation_metrics.csv").open(
        newline="",
        encoding="utf-8",
    ) as stream:
        rows = list(csv.DictReader(stream))
    selected = [row for row in rows if int(row["global_step"]) == step]
    if len(selected) != 1:
        raise ValueError(f"cannot resolve selected validation row for {run_name}")
    row = selected[0]
    return {
        "run_name": run_name,
        "global_step": step,
        "selection_feasible": bool(float(row["selection_feasible"])),
        **{metric: float(row[metric]) for metric in METRICS},
    }


def main() -> int:
    """Write exact selected rows and across-training-seed summaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--five-seed-controls",
        action="store_true",
        help="include newly completed seeds 3 and 4 for the exploratory controls",
    )
    parser.add_argument("--output", default="outputs/stage3/validation_summary.json")
    args = parser.parse_args()
    methods = dict(METHODS)
    if args.five_seed_controls:
        methods["flat_graph_critic"] = [
            f"stage3_flat_graph_critic_phaseb_seed{seed}" for seed in range(5)
        ]
        methods["reachability_graph_critic"] = [
            f"stage3_reachability_graph_critic_phaseb_seed{seed}" for seed in range(5)
        ]
    selected = {
        method: [_selected_row(run_name) for run_name in run_names]
        for method, run_names in methods.items()
    }
    summaries = {
        method: {
            metric: descriptive_statistics(
                [float(row[metric]) for row in rows],
                seed=370 + index,
            )
            for index, metric in enumerate(METRICS)
        }
        for method, rows in selected.items()
    }
    result = {
        "partition": "stage3_validation_seeds",
        "used_for_selection": True,
        "selected_checkpoint_rows": selected,
        "across_training_seed_summaries": summaries,
        "all_selected_checkpoints_feasible": {
            method: bool(np.all([row["selection_feasible"] for row in rows]))
            for method, rows in selected.items()
        },
    }
    destination = Path(args.output)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(result, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
