#!/usr/bin/env python
"""Aggregate both frozen five-seed Stage 4 safety interventions."""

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


def _validation_screens() -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method in ("da", "dac"):
        for intervention in ("reward_low", "cbf", "mpc"):
            source = Path(
                f"outputs/stage4/safety_screen/{method}_{intervention}/aggregate_metrics.json"
            )
            if not source.is_file():
                raise FileNotFoundError(source)
            values = json.loads(source.read_text(encoding="utf-8"))
            rows.append(
                {
                    "method": method,
                    "intervention": intervention,
                    "raw_interception_rate": values["raw_mean_interception_rate"],
                    "intervention_interception_rate": values["filtered_mean_interception_rate"],
                    "raw_collision_contact_time_seconds": values[
                        "raw_mean_collision_contact_time_seconds"
                    ],
                    "intervention_collision_contact_time_seconds": values[
                        "filtered_mean_collision_contact_time_seconds"
                    ],
                    "raw_episodes_with_collision": values["raw_mean_episodes_with_collision"],
                    "intervention_episodes_with_collision": values[
                        "filtered_mean_episodes_with_collision"
                    ],
                    "raw_boundary_contact_time_seconds": values[
                        "raw_mean_boundary_contact_time_seconds"
                    ],
                    "intervention_boundary_contact_time_seconds": values[
                        "filtered_mean_boundary_contact_time_seconds"
                    ],
                    "relative_interception_loss": values["relative_interception_loss"],
                    "fallback_activation_rate": values["fallback_activation_rate"],
                    "p95_intervention_latency_seconds": values["p95_shield_latency_seconds"],
                }
            )
    return rows


def _reward_sensitivity() -> list[dict[str, Any]]:
    source = Path("outputs/stage4/stage43_reward_bridge_validation/comparison_summary.json")
    if not source.is_file():
        raise FileNotFoundError(source)
    rows = json.loads(source.read_text(encoding="utf-8"))
    return [
        {
            "policy": row["policy"],
            "interception_rate": row["mean_interception_rate"],
            "collision_contact_time_seconds": row["mean_collision_contact_time_seconds"],
            "boundary_contact_time_seconds": row["mean_boundary_contact_time_seconds"],
        }
        for row in rows
    ]


def _analyze_candidate(candidate: dict[str, Any]) -> dict[str, Any]:
    identity = f"{candidate['method']}_{candidate['intervention']}"
    rows: list[dict[str, Any]] = []
    for seed in range(5):
        source = Path(f"outputs/stage4/safety_test/{identity}_seed{seed}/aggregate_metrics.json")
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
    targets = {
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
    }
    return {
        **candidate,
        "seed_results": seed_results,
        "across_training_seed_statistics": statistics,
        "engineering_targets": targets,
    }


def main() -> int:
    marker = Path("reports/stage43_safety_freeze.json")
    if not marker.is_file():
        raise FileNotFoundError(marker)
    freeze = json.loads(marker.read_text(encoding="utf-8"))
    candidates = [_analyze_candidate(item) for item in freeze["candidates"]]
    validation_screens = _validation_screens()
    reward_sensitivity = _reward_sensitivity()
    result = {
        "partition": "stage4_safety_test_seeds",
        "formal_guarantee": False,
        "selection_partition": "stage4_validation_seeds",
        "primary_candidate": {
            "method": candidates[0]["method"],
            "intervention": candidates[0]["intervention"],
        },
        "validation_screens": validation_screens,
        "reward_penalty_bridge_sensitivity": reward_sensitivity,
        "candidates": candidates,
    }
    output = Path("outputs/stage4/stage43_statistics.json")
    output.write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Stage 4.3 Safety Intervention",
        "",
        "Validation ranked and froze two interventions before the sealed "
        "100-scenario safety partition was opened. Training seed is the replicate. "
        "These are engineering interventions and provide no formal safety guarantee.",
        "",
        "## Validation-only screening",
        "",
        "| Method | Intervention | Raw interception | Intervention interception | "
        "Raw collision contact (s) | Intervention contact (s) | "
        "Raw collision episodes | Intervention collision episodes | "
        "Raw boundary contact (s) | Intervention boundary contact (s) | "
        "Fallback | p95 latency (ms) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in validation_screens:
        lines.append(
            f"| {row['method']} | {row['intervention']} | "
            f"{row['raw_interception_rate']:.3f} | "
            f"{row['intervention_interception_rate']:.3f} | "
            f"{row['raw_collision_contact_time_seconds']:.3f} | "
            f"{row['intervention_collision_contact_time_seconds']:.3f} | "
            f"{row['raw_episodes_with_collision']:.3f} | "
            f"{row['intervention_episodes_with_collision']:.3f} | "
            f"{row['raw_boundary_contact_time_seconds']:.3f} | "
            f"{row['intervention_boundary_contact_time_seconds']:.3f} | "
            f"{row['fallback_activation_rate']:.3f} | "
            f"{1000 * row['p95_intervention_latency_seconds']:.2f} |"
        )
    lines.extend(
        [
            "",
            "MPC was not retained: on D-A it increased collision contact from "
            "1.112 s to 7.828 s, lost 20.8% relative interception, activated fallback "
            "on 24.5% of calls, and reached 624 ms p95 latency. D-AC + CBF had a "
            "strong seed-0 safety trade-off, but D-AC was rejected by the prior "
            "five-seed architecture freeze. The retained D-A pair is therefore "
            "reward-low plus CBF. Neither met every validation engineering target.",
            "",
            "## Reward-penalty bridge sensitivity",
            "",
            "| Policy | Interception | Collision contact (s) | Boundary contact (s) |",
            "|---|---:|---:|---:|",
        ]
    )
    for row in reward_sensitivity:
        lines.append(
            f"| {row['policy']} | {row['interception_rate']:.3f} | "
            f"{row['collision_contact_time_seconds']:.3f} | "
            f"{row['boundary_contact_time_seconds']:.3f} |"
        )
    for candidate in candidates:
        identity = f"{candidate['method']} + {candidate['intervention']}"
        lines.extend(
            [
                "",
                f"## {identity}",
                "",
                "| Seed | Raw interception | Intervention interception | "
                "Raw collision contact (s) | Intervention contact (s) | "
                "Raw boundary contact (s) | Intervention boundary contact (s) | "
                "Activation | Fallback | p95 latency (ms) |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for seed, values in candidate["seed_results"].items():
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
        targets = candidate["engineering_targets"]
        lines.extend(
            [
                "",
                f"Collision-contact reduction: "
                f"{100 * targets['collision_contact_reduction_fraction']:.1f}%; "
                f"episodes-with-collision reduction: "
                f"{100 * targets['episodes_with_collision_reduction_fraction']:.1f}%; "
                f"relative interception loss: "
                f"{100 * targets['mean_relative_interception_loss']:.1f}%.",
                "",
                "| Metric | Raw mean | Intervention mean |",
                "|---|---:|---:|",
                f"| Unique collision events | "
                f"{candidate['across_training_seed_statistics']['raw_unique_collision_events']['mean']:.3f} | "
                f"{candidate['across_training_seed_statistics']['filtered_unique_collision_events']['mean']:.3f} |",
                f"| Collision pair-steps | "
                f"{candidate['across_training_seed_statistics']['raw_collision_pair_steps']['mean']:.3f} | "
                f"{candidate['across_training_seed_statistics']['filtered_collision_pair_steps']['mean']:.3f} |",
                f"| Minimum defender separation | "
                f"{candidate['across_training_seed_statistics']['raw_minimum_defender_defender_separation']['mean']:.3f} | "
                f"{candidate['across_training_seed_statistics']['filtered_minimum_defender_defender_separation']['mean']:.3f} |",
                f"| Boundary entry events | "
                f"{candidate['across_training_seed_statistics']['raw_boundary_entry_events']['mean']:.3f} | "
                f"{candidate['across_training_seed_statistics']['filtered_boundary_entry_events']['mean']:.3f} |",
                f"| Boundary violation steps | "
                f"{candidate['across_training_seed_statistics']['raw_boundary_violation_steps']['mean']:.3f} | "
                f"{candidate['across_training_seed_statistics']['filtered_boundary_violation_steps']['mean']:.3f} |",
                f"| Total energy consumed | "
                f"{candidate['across_training_seed_statistics']['raw_total_energy_consumed']['mean']:.3f} | "
                f"{candidate['across_training_seed_statistics']['filtered_total_energy_consumed']['mean']:.3f} |",
                "",
                f"Across-seed mean correction norm: "
                f"{candidate['across_training_seed_statistics']['mean_action_correction_norm']['mean']:.3f}; "
                f"p95 correction norm: "
                f"{candidate['across_training_seed_statistics']['p95_action_correction_norm']['mean']:.3f}; "
                f"infeasibility rate: "
                f"{100 * candidate['across_training_seed_statistics']['infeasibility_rate']['mean']:.1f}%; "
                f"fallback rate: "
                f"{100 * candidate['across_training_seed_statistics']['fallback_activation_rate']['mean']:.1f}%.",
            ]
        )
    lines.extend(
        [
            "",
            "Reward-penalty sensitivity was evaluated with the unmodified mission "
            "reward. CBF and MPC report correction, infeasibility, fallback, and "
            "latency metrics. Neither retained intervention met the 50% collision "
            "contact and collision-episode targets on the sealed safety test. The "
            "results are partial engineering trade-offs, not a safety guarantee. "
            "Negative trade-offs are retained.",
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
