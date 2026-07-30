#!/usr/bin/env python
"""Aggregate the frozen five-seed Stage 4 safety intervention."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from uav_swarm_defense.evaluation.statistics import descriptive_statistics

METRICS = (
    "interception_rate",
    "unique_collision_events",
    "collision_pair_steps",
    "collision_contact_time_seconds",
    "episodes_with_collision",
    "minimum_defender_defender_separation",
    "boundary_entry_events",
    "boundary_violation_steps",
    "boundary_contact_time_seconds",
    "total_energy_consumed",
)


def main() -> int:
    marker = Path("reports/stage43_safety_freeze.json")
    if not marker.is_file():
        raise FileNotFoundError(marker)
    freeze = json.loads(marker.read_text(encoding="utf-8"))
    method = freeze["method"]
    intervention = freeze["intervention"]
    rows: list[dict[str, Any]] = []
    for seed in range(5):
        source = Path(
            f"outputs/stage4/safety_test/{method}_{intervention}_seed{seed}/aggregate_metrics.json"
        )
        if not source.is_file():
            raise FileNotFoundError(source)
        rows.append(json.loads(source.read_text(encoding="utf-8")))
    seed_results = {
        seed: {
            "shield_activation_fraction": row["shield_activation_fraction"],
            "mean_action_correction_norm": row["mean_action_correction_norm"],
            "p95_action_correction_norm": row["p95_action_correction_norm"],
            "infeasibility_rate": row["infeasibility_rate"],
            "fallback_activation_rate": row["fallback_activation_rate"],
            "mean_shield_latency_seconds": row["mean_shield_latency_seconds"],
            "p95_shield_latency_seconds": row["p95_shield_latency_seconds"],
            "relative_interception_loss": row["relative_interception_loss"],
            **{f"raw_{metric}": row[f"raw_mean_{metric}"] for metric in METRICS},
            **{f"filtered_{metric}": row[f"filtered_mean_{metric}"] for metric in METRICS},
        }
        for seed, row in enumerate(rows)
    }
    statistics = {
        metric: descriptive_statistics(
            [float(values[metric]) for values in seed_results.values()],
            seed=430 + index,
        )
        for index, metric in enumerate(next(iter(seed_results.values())))
    }
    raw_collision = statistics["raw_collision_contact_time_seconds"]["mean"]
    filtered_collision = statistics["filtered_collision_contact_time_seconds"]["mean"]
    raw_collision_episodes = statistics["raw_episodes_with_collision"]["mean"]
    filtered_collision_episodes = statistics["filtered_episodes_with_collision"]["mean"]
    result = {
        "method": method,
        "intervention": intervention,
        "partition": "stage4_safety_test_seeds",
        "formal_guarantee": False,
        "seed_results": seed_results,
        "across_training_seed_statistics": statistics,
        "engineering_targets": {
            "collision_contact_reduction_fraction": (
                (raw_collision - filtered_collision) / max(raw_collision, 1e-12)
            ),
            "episodes_with_collision_reduction_fraction": (
                (raw_collision_episodes - filtered_collision_episodes)
                / max(raw_collision_episodes, 1e-12)
            ),
            "mean_relative_interception_loss": statistics["relative_interception_loss"]["mean"],
            "contact_target_met": filtered_collision <= 0.5 * raw_collision,
            "collision_episode_target_met": (
                filtered_collision_episodes <= 0.5 * raw_collision_episodes
            ),
            "interception_target_met": (statistics["relative_interception_loss"]["mean"] <= 0.10),
        },
    }
    output = Path("outputs/stage4/stage43_statistics.json")
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Stage 4.3 Safety Intervention",
        "",
        f"Validation selected `{method} + {intervention}` before the sealed "
        "100-scenario safety partition was opened. The filter is an engineering "
        "intervention and provides no formal safety guarantee.",
        "",
        "| Seed | Raw interception | Filtered interception | Raw collision contact (s) | "
        "Filtered contact (s) | Raw boundary contact (s) | Filtered boundary contact (s) | "
        "Activation | Fallback | p95 latency (ms) |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for seed, values in seed_results.items():
        lines.append(
            f"| {seed} | {values['raw_interception_rate']:.3f} | "
            f"{values['filtered_interception_rate']:.3f} | "
            f"{values['raw_collision_contact_time_seconds']:.3f} | "
            f"{values['filtered_collision_contact_time_seconds']:.3f} | "
            f"{values['raw_boundary_contact_time_seconds']:.3f} | "
            f"{values['filtered_boundary_contact_time_seconds']:.3f} | "
            f"{values['shield_activation_fraction']:.3f} | "
            f"{values['fallback_activation_rate']:.3f} | "
            f"{1000 * values['p95_shield_latency_seconds']:.2f} |"
        )
    targets = result["engineering_targets"]
    lines.extend(
        [
            "",
            "## Engineering targets",
            "",
            f"- Collision-contact reduction: "
            f"{100 * targets['collision_contact_reduction_fraction']:.1f}%.",
            f"- Episodes-with-collision reduction: "
            f"{100 * targets['episodes_with_collision_reduction_fraction']:.1f}%.",
            f"- Mean relative interception loss: "
            f"{100 * targets['mean_relative_interception_loss']:.1f}%.",
            "",
            "Reward-penalty sensitivity and both unselected filters remain controls; "
            "their validation outputs are retained under `outputs/stage4/safety_screen` "
            "and are not described as guarantees.",
        ]
    )
    Path("reports/stage43_safety_intervention.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
