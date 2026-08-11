#!/usr/bin/env python
"""Aggregate the frozen Stage 3 sealed-test comparison without pseudoreplication."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.evaluation.statistics import (
    hierarchical_policy_summary,
    paired_statistics,
)

METHODS = {
    "f0_ippo_phaseb": ("stage27_ippo_fixed_phaseb_full_seed{seed}__best_mission", 5),
    "c0_m1_mappo": ("mappo_fixed_seed{seed}__best", 3),
    "c1_m2_mappo": ("stage27_mappo_fixed_full_transfer_seed{seed}__best_mission", 5),
    "c1_m2_actor_only": (
        "stage27_mappo_fixed_actor_only_seed{seed}__best_mission",
        5,
    ),
    "s1_deepsets": ("stage3_deepsets_final_seed{seed}__best_mission", 5),
    "g2_relation_distance": (
        "stage3_relation_distance_final_seed{seed}__best_mission",
        5,
    ),
    "g4_reachability": ("stage3_reachability_final_seed{seed}__best_mission", 5),
    "g5_reachability_topk": (
        "stage3_reachability_topk_final_seed{seed}__best_mission",
        5,
    ),
    "gc_flat_graph_critic": (
        "stage3_flat_graph_critic_final_seed{seed}__best_mission",
        3,
    ),
    "gac_reachability_graph_critic": (
        "stage3_reachability_graph_critic_final_seed{seed}__best_mission",
        3,
    ),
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
    "episodes_with_collision",
    "minimum_defender_defender_separation",
    "boundary_entry_events",
    "boundary_contact_time_seconds",
    "energy_exhaustion_events",
    "target_assignment_conflicts",
    "target_switch_count",
    "redundant_pursuit_time",
    "coalition_capture_count",
)
COMPARISONS = {
    "m2_minus_ippo": ("f0_ippo_phaseb", "c1_m2_mappo"),
    "m2_team_minus_actor_only": ("c1_m2_actor_only", "c1_m2_mappo"),
    "deepsets_minus_ippo": ("f0_ippo_phaseb", "s1_deepsets"),
    "generic_graph_minus_deepsets": ("s1_deepsets", "g2_relation_distance"),
    "reachability_minus_generic": ("g2_relation_distance", "g4_reachability"),
    "topk_minus_full_reachability": ("g4_reachability", "g5_reachability_topk"),
    "topk_minus_ippo": ("f0_ippo_phaseb", "g5_reachability_topk"),
    "graph_critic_minus_m2_for_reachability": (
        "g4_reachability",
        "gac_reachability_graph_critic",
    ),
    "graph_actor_minus_flat_with_graph_critic": (
        "gc_flat_graph_critic",
        "gac_reachability_graph_critic",
    ),
    "graph_actor_critic_minus_distance": (
        "g2_relation_distance",
        "gac_reachability_graph_critic",
    ),
}


def _read(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _number(value: str) -> float:
    if value == "True":
        return 1.0
    if value == "False":
        return 0.0
    return float(value)


def _mean(rows: list[dict[str, str]], metric: str) -> float:
    return float(np.mean([_number(row[metric]) for row in rows]))


def main() -> int:
    """Write seed-level summaries, hierarchical intervals, and paired effects."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input",
        default="outputs/stage3/sealed_primary/paired_episode_metrics.csv",
    )
    parser.add_argument(
        "--output",
        default="outputs/stage3/stage3_primary_statistics.json",
    )
    parser.add_argument("--expected-episodes", type=int, default=100)
    parser.add_argument(
        "--five-seed-controls",
        action="store_true",
        help=(
            "require seeds 0--4 for M1, flat+graph critic, and graph actor+graph critic "
            "in a post-hoc completion matrix"
        ),
    )
    args = parser.parse_args()
    rows = _read(Path(args.input))

    methods = dict(METHODS)
    if args.five_seed_controls:
        for method in (
            "c0_m1_mappo",
            "gc_flat_graph_critic",
            "gac_reachability_graph_critic",
        ):
            pattern, _seed_count = methods[method]
            methods[method] = (pattern, 5)

    selected: dict[str, dict[int, list[dict[str, str]]]] = {}
    seed_summaries: dict[str, dict[int, dict[str, float]]] = {}
    hierarchical_rows: list[dict[str, Any]] = []
    for method, (pattern, seed_count) in methods.items():
        selected[method] = {}
        seed_summaries[method] = {}
        for training_seed in range(seed_count):
            policy = pattern.format(seed=training_seed)
            policy_rows = [row for row in rows if row["policy"] == policy]
            if len(policy_rows) != args.expected_episodes:
                raise ValueError(
                    f"expected {args.expected_episodes} rows for {policy}, got {len(policy_rows)}"
                )
            selected[method][training_seed] = policy_rows
            seed_summaries[method][training_seed] = {
                metric: _mean(policy_rows, metric) for metric in METRICS
            }
            hierarchical_rows.extend(
                {
                    "policy": method,
                    "training_seed": training_seed,
                    **{metric: _number(row[metric]) for metric in METRICS},
                }
                for row in policy_rows
            )

    hierarchical = {
        metric: hierarchical_policy_summary(
            hierarchical_rows,
            metric,
            resamples=10_000,
            seed=300 + index,
        )
        for index, metric in enumerate(METRICS)
    }
    training_seed_effects = {
        comparison: {
            metric: paired_statistics(
                [
                    seed_summaries[reference][seed][metric]
                    for seed in range(
                        min(
                            len(seed_summaries[reference]),
                            len(seed_summaries[candidate]),
                        )
                    )
                ],
                [
                    seed_summaries[candidate][seed][metric]
                    for seed in range(
                        min(
                            len(seed_summaries[reference]),
                            len(seed_summaries[candidate]),
                        )
                    )
                ],
                resamples=10_000,
                seed=330 + index,
            )
            for index, metric in enumerate(METRICS)
        }
        for comparison, (reference, candidate) in COMPARISONS.items()
    }

    scenario_level: dict[str, dict[str, dict[str, float]]] = {}
    for reference_name in ("random", "assignment_policy"):
        reference = {
            int(row["episode_seed"]): float(row["interception_rate"])
            for row in rows
            if row["policy"] == reference_name
        }
        if len(reference) != args.expected_episodes:
            raise ValueError(f"incomplete sealed heuristic rows for {reference_name}")
        scenario_level[reference_name] = {}
        for method, by_seed in selected.items():
            candidate_means = []
            reference_values = []
            for episode_seed in sorted(reference):
                values = [
                    float(
                        next(
                            row["interception_rate"]
                            for row in policy_rows
                            if int(row["episode_seed"]) == episode_seed
                        )
                    )
                    for policy_rows in by_seed.values()
                ]
                candidate_means.append(float(np.mean(values)))
                reference_values.append(reference[episode_seed])
            scenario_level[reference_name][method] = paired_statistics(
                reference_values,
                candidate_means,
                resamples=10_000,
                seed=360,
            )

    result = {
        "partition": {
            "name": "stage3_sealed_test_seeds",
            "episode_count": args.expected_episodes,
            "used_for_method_or_checkpoint_selection": False,
        },
        "training_seed_counts": {
            method: seed_count for method, (_pattern, seed_count) in methods.items()
        },
        "method_seed_summaries": seed_summaries,
        "hierarchical_statistics": hierarchical,
        "training_seed_paired_effects": training_seed_effects,
        "scenario_level_mean_policy_paired_vs_heuristics": scenario_level,
        "notes": [
            "Episodes are aggregated within training seed before across-seed inference.",
            (
                "C0 M1 remains a short Stage 2.7 diagnostic even when its seed count is "
                "extended to five; equal n does not make its training protocol matched."
                if args.five_seed_controls
                else "C0 M1 is a frozen Stage 2.7 diagnostic with three available seeds."
            ),
            (
                "Seeds 3 and 4 for the three exploratory controls were added post hoc after "
                "the original three-seed sealed result was observed."
                if args.five_seed_controls
                else "The sealed partition was evaluated only after architecture freeze."
            ),
        ],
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
