#!/usr/bin/env python
"""Aggregate Stage 4.1 by training seed and render the required report."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np

from uav_swarm_defense.evaluation.statistics import (
    descriptive_statistics,
    paired_statistics,
)

METRICS = (
    "interception_rate",
    "penetrations",
    "perfect_defense",
    "unique_collision_events",
    "collision_pair_steps",
    "collision_contact_time_seconds",
    "episodes_with_collision",
    "boundary_entry_events",
    "boundary_violation_steps",
    "boundary_contact_time_seconds",
    "deterministic_policy_return",
    "mean_actor_inference_seconds",
)


def _run(method: str, seed: int) -> str:
    if method == "D-A":
        return f"stage3_relation_distance_final_seed{seed}"
    if method == "D-AC":
        return f"stage4_dac_final_seed{seed}"
    if method == "D-C":
        return (
            f"stage3_flat_graph_critic_final_seed{seed}"
            if seed < 3
            else f"stage4_dc_final_seed{seed}"
        )
    return (
        f"stage3_reachability_graph_critic_final_seed{seed}"
        if seed < 3
        else f"stage4_rac_final_seed{seed}"
    )


def _number(value: str) -> float:
    if value == "True":
        return 1.0
    if value == "False":
        return 0.0
    return float(value)


def _training_diagnostics(run: str) -> dict[str, float]:
    with Path(f"runs/{run}/training_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    tail = rows[-min(20, len(rows)) :]
    manifest = json.loads(Path(f"runs/{run}/manifest.json").read_text(encoding="utf-8"))
    summary = Path(f"runs/{run}/reports/run_summary.md").read_text(encoding="utf-8")
    match = re.search(r"Wall-clock seconds: ([0-9.]+)", summary)
    return {
        "actor_parameter_count": float(manifest["actor_parameter_count"]),
        "critic_parameter_count": float(manifest["critic_parameter_count"]),
        "critic_explained_variance": float(
            np.mean([float(row["explained_variance"]) for row in tail])
        ),
        "actor_gradient_norm": float(np.mean([float(row["actor_gradient_norm"]) for row in tail])),
        "critic_gradient_norm": float(
            np.mean([float(row["critic_gradient_norm"]) for row in tail])
        ),
        "training_wall_time_seconds": float(match.group(1)) if match else 0.0,
    }


def main() -> int:
    source = Path("outputs/stage4/stage41_confirmation/paired_episode_metrics.csv")
    if not source.is_file():
        raise FileNotFoundError(source)
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    by_method: dict[str, dict[int, dict[str, float]]] = {}
    diagnostics: dict[str, dict[int, dict[str, float]]] = {}
    for method in ("D-A", "D-C", "D-AC", "R-AC"):
        by_method[method] = {}
        diagnostics[method] = {}
        for seed in range(5):
            run = _run(method, seed)
            policy = f"{run}__best_mission"
            selected = [row for row in rows if row["policy"] == policy]
            if len(selected) != 100:
                raise ValueError(f"expected 100 confirmation rows for {policy}")
            by_method[method][seed] = {
                metric: float(np.mean([_number(row[metric]) for row in selected]))
                for metric in METRICS
            }
            diagnostics[method][seed] = _training_diagnostics(run)
    summary = {
        method: {
            metric: descriptive_statistics(
                [by_method[method][seed][metric] for seed in range(5)],
                seed=410 + index,
            )
            for index, metric in enumerate(METRICS)
        }
        for method in by_method
    }
    effects = {
        comparison: {
            metric: paired_statistics(
                [by_method[reference][seed][metric] for seed in range(5)],
                [by_method[candidate][seed][metric] for seed in range(5)],
                seed=450 + index,
            )
            for index, metric in enumerate(METRICS)
        }
        for comparison, (reference, candidate) in {
            "D-AC_minus_D-A": ("D-A", "D-AC"),
            "D-AC_minus_R-AC": ("R-AC", "D-AC"),
            "D-AC_minus_D-C": ("D-C", "D-AC"),
        }.items()
    }
    scenario_effects: dict[str, dict[str, dict[str, float]]] = {}
    for comparison, (reference, candidate) in {
        "D-AC_minus_D-A": ("D-A", "D-AC"),
        "D-AC_minus_R-AC": ("R-AC", "D-AC"),
        "D-AC_minus_D-C": ("D-C", "D-AC"),
    }.items():
        scenario_effects[comparison] = {}
        for index, metric in enumerate(METRICS):
            reference_values: list[float] = []
            candidate_values: list[float] = []
            for seed in range(5):
                reference_policy = f"{_run(reference, seed)}__best_mission"
                candidate_policy = f"{_run(candidate, seed)}__best_mission"
                reference_by_episode = {
                    int(row["episode_seed"]): _number(row[metric])
                    for row in rows
                    if row["policy"] == reference_policy
                }
                candidate_by_episode = {
                    int(row["episode_seed"]): _number(row[metric])
                    for row in rows
                    if row["policy"] == candidate_policy
                }
                if reference_by_episode.keys() != candidate_by_episode.keys():
                    raise ValueError(
                        f"unpaired confirmation scenarios for {comparison}, seed {seed}"
                    )
                for episode_seed in sorted(reference_by_episode):
                    reference_values.append(reference_by_episode[episode_seed])
                    candidate_values.append(candidate_by_episode[episode_seed])
            scenario_effects[comparison][metric] = paired_statistics(
                reference_values,
                candidate_values,
                seed=490 + index,
            )
    result: dict[str, Any] = {
        "partition": "stage4_confirmation_test_seeds",
        "training_seed_is_primary_replicate": True,
        "seed_results": by_method,
        "training_diagnostics": diagnostics,
        "across_seed_statistics": summary,
        "paired_training_seed_effects": effects,
        "paired_scenario_descriptive_effects": scenario_effects,
        "paired_scenario_inference_warning": (
            "scenario pairs are descriptive repeated observations; training seed "
            "remains the primary inferential replicate"
        ),
    }
    output = Path("outputs/stage4/stage41_statistics.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Stage 4.1 Distance Graph Actor-Critic",
        "",
        "The architecture was frozen on validation before the 100-scenario "
        "confirmation partition was opened. Training seed is the replicate.",
        "",
        "| Method | Seed | Interception | Penetrations | Perfect defense | "
        "Collision events | Collision contact (s) | Boundary contact (s) | Return |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for method, seed_rows in by_method.items():
        for seed, values in seed_rows.items():
            lines.append(
                f"| {method} | {seed} | {values['interception_rate']:.3f} | "
                f"{values['penetrations']:.2f} | {values['perfect_defense']:.3f} | "
                f"{values['unique_collision_events']:.2f} | "
                f"{values['collision_contact_time_seconds']:.2f} | "
                f"{values['boundary_contact_time_seconds']:.2f} | "
                f"{values['deterministic_policy_return']:.2f} |"
            )
    lines.extend(
        [
            "",
            "## Across-seed interception",
            "",
            "| Method | Mean | SD | Median | IQR | 95% bootstrap interval |",
            "|---|---:|---:|---:|---:|---:|",
        ]
    )
    for method, values in summary.items():
        item = values["interception_rate"]
        lines.append(
            f"| {method} | {item['mean']:.3f} | "
            f"{item['standard_deviation']:.3f} | {item['median']:.3f} | "
            f"{item['interquartile_range']:.3f} | "
            f"[{item['ci95_lower']:.3f}, {item['ci95_upper']:.3f}] |"
        )
    lines.extend(
        [
            "",
            "## RQ1 decision",
            "",
            "D-A remains the frozen Stage 4 base controller. D-AC does not support H1: "
            f"its paired mean interception difference versus D-A is "
            f"{effects['D-AC_minus_D-A']['interception_rate']['difference_mean']:+.3f}, "
            "and one training seed collapsed. D-AC therefore remains an unstable "
            "exploratory result rather than the primary method. D-C remains weak, "
            "supporting the conclusion that relational actor structure—not the graph "
            "critic alone—is necessary. R-AC is reported as a direct comparator; the "
            "separate Stage 4.2 oracle diagnostic prevents interpreting its result as "
            "evidence that the reachability prior is causally beneficial.",
            "",
            "## Training and inference diagnostics",
            "",
            "| Method | Actor parameters | Critic parameters | Tail critic EV | "
            "Actor grad norm | Critic grad norm | Actor latency (ms) | "
            "Training wall time (h) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for method, seed_diagnostics in diagnostics.items():
        method_diagnostics = list(seed_diagnostics.values())
        lines.append(
            f"| {method} | "
            f"{np.mean([row['actor_parameter_count'] for row in method_diagnostics]):.0f} | "
            f"{np.mean([row['critic_parameter_count'] for row in method_diagnostics]):.0f} | "
            f"{np.mean([row['critic_explained_variance'] for row in method_diagnostics]):.3f} | "
            f"{np.mean([row['actor_gradient_norm'] for row in method_diagnostics]):.3f} | "
            f"{np.mean([row['critic_gradient_norm'] for row in method_diagnostics]):.3f} | "
            f"{1000 * summary[method]['mean_actor_inference_seconds']['mean']:.3f} | "
            f"{np.mean([row['training_wall_time_seconds'] for row in method_diagnostics]) / 3600:.2f} |"
        )
    lines.extend(
        [
            "",
            "## Diagnostics and boundary",
            "",
            "The table reports five-seed means. Per-seed parameter counts, tail explained "
            "variance and gradient norms, training wall time, and actor latency are "
            "archived in `outputs/stage4/stage41_statistics.json`.",
            "",
            "Paired training-seed effects are the primary comparisons. Paired "
            "scenario effects are also archived as descriptive repeated observations; "
            "they are not treated as independent training replicates.",
            "",
            "D-AC means distance-relation graph actor plus graph team critic. It is not "
            "called reachability-aware. No formal safety claim is made.",
        ]
    )
    Path("reports/stage41_distance_graph_actor_critic.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
