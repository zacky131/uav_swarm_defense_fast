#!/usr/bin/env python
"""Render the complete observed-versus-oracle reachability diagnostic report."""

from __future__ import annotations

import json
import statistics
from pathlib import Path

from run_stage42_training import VARIANTS


def main() -> int:
    comparison_path = Path("outputs/stage4/stage42_validation/comparison_summary.json")
    diagnostic_path = Path("outputs/stage4/reachability_diagnostic/diagnostic_manifest.json")
    screen_path = Path("outputs/stage4/stage42_bridge_validation/comparison_summary.json")
    freeze_path = Path("reports/stage42_retention_freeze.json")
    if not all(
        path.is_file() for path in (comparison_path, diagnostic_path, screen_path, freeze_path)
    ):
        raise FileNotFoundError("Stage 4.2 validation and feature diagnostics are required")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    screen = json.loads(screen_path.read_text(encoding="utf-8"))
    freeze = json.loads(freeze_path.read_text(encoding="utf-8"))
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    by_policy = {row["policy"]: row for row in comparison}
    screen_by_policy = {row["policy"]: row for row in screen}
    screen_names = {
        "distance": "stage3_p1_relation_distance_phaseb_seed0__best_mission",
        **{variant: f"stage4_reach_{variant}_bridge_seed0__best_mission" for variant in VARIANTS},
    }
    screen_results = {name: screen_by_policy[policy] for name, policy in screen_names.items()}
    retained = list(freeze["retained_observed_variants"])
    final_seed_results = {
        "distance": [
            by_policy[f"stage3_relation_distance_final_seed{seed}__best_mission"]
            for seed in range(3)
        ],
        **{
            variant: [
                by_policy[f"stage4_reach_{variant}_final_seed{seed}__best_mission"]
                for seed in range(3)
            ]
            for variant in retained
        },
        "oracle": [by_policy["stage4_reach_oracle_final_seed0__best_mission"]],
    }
    final_summaries = {}
    for variant, rows in final_seed_results.items():
        values = [float(row["mean_interception_rate"]) for row in rows]
        final_summaries[variant] = {
            "training_seed_count": len(values),
            "mean_interception_rate": statistics.mean(values),
            "sample_standard_deviation": statistics.stdev(values) if len(values) > 1 else None,
            "median_interception_rate": statistics.median(values),
        }
    distance_values = [
        float(row["mean_interception_rate"]) for row in final_seed_results["distance"]
    ]
    for variant in retained:
        variant_values = [
            float(row["mean_interception_rate"]) for row in final_seed_results[variant]
        ]
        differences = [
            value - distance
            for value, distance in zip(variant_values, distance_values, strict=True)
        ]
        final_summaries[variant]["paired_seed_differences_vs_distance"] = differences
        final_summaries[variant]["mean_paired_seed_difference_vs_distance"] = statistics.mean(
            differences
        )
    oracle_difference = (
        float(final_seed_results["oracle"][0]["mean_interception_rate"]) - distance_values[0]
    )
    final_summaries["oracle"]["seed0_difference_vs_distance"] = oracle_difference
    output = {
        "selection_partition": "stage4_validation_seeds",
        "bridge_seed0_screen": screen_results,
        "retained_observed_variants": retained,
        "fixed_team_final_seed_results": final_seed_results,
        "fixed_team_final_summaries": final_summaries,
        "oracle_diagnostic": next(
            item for item in diagnostic["manifests"] if item["variant"] == "oracle"
        ),
        "oracle_policy_performance_available": True,
        "scientific_decision": (
            "Remove reachability from the Stage 4 primary method. Oracle reachability "
            "did not improve the seed-matched distance control, and neither retained "
            "observed variant produced a clear three-seed improvement."
        ),
        "decision_status": "observed-versus-oracle policy diagnostic complete",
    }
    Path("outputs/stage4/stage42_statistics.json").write_text(
        json.dumps(output, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Stage 4.2 Reachability Diagnostic",
        "",
        "All policy retention decisions below use the 50-scenario validation "
        "partition. The oracle feature extractor uses simulator truth only in a "
        "separately labeled diagnostic path and is blocked from deployment and PPO "
        "training through the ordinary policy CLI.",
        "",
        "| Variant | Mean interception | Collision contact (s) | Boundary contact (s) |",
        "|---|---:|---:|---:|",
    ]
    for variant in ("distance", *VARIANTS):
        result = screen_results[variant]
        lines.append(
            f"| {variant} | {result['mean_interception_rate']:.3f} | "
            f"{result['mean_collision_contact_time_seconds']:.3f} | "
            f"{result['mean_boundary_contact_time_seconds']:.3f} |"
        )
    lines.extend(
        [
            "",
            f"Validation retained at most two observed variants: "
            f"`{retained[0]}` and `{retained[1]}`.",
            "",
            "## Oracle boundary and conclusion",
            "",
            "The oracle computation and policy paths are verified. Their manifests record "
            "`oracle_features: true`, `deployment_allowed: false`, and "
            "`ground_truth_simulator_state`. The oracle actor receives truth-derived "
            "T_pen, T_int, and rho only for attacker slots already visible in its local "
            "observation; it remains a non-deployable diagnostic trained only through "
            "the dedicated oracle command.",
            "",
            "## Fixed-team validation decision",
            "",
            "| Variant | Training seeds | Mean interception | SD | Paired mean vs distance |",
            "|---|---:|---:|---:|---:|",
            f"| distance | 3 | {final_summaries['distance']['mean_interception_rate']:.3f} | "
            f"{final_summaries['distance']['sample_standard_deviation']:.3f} | — |",
            *[
                f"| {variant} | 3 | "
                f"{final_summaries[variant]['mean_interception_rate']:.3f} | "
                f"{final_summaries[variant]['sample_standard_deviation']:.3f} | "
                f"{final_summaries[variant]['mean_paired_seed_difference_vs_distance']:+.3f} |"
                for variant in retained
            ],
            f"| oracle | 1 | {final_summaries['oracle']['mean_interception_rate']:.3f} | "
            f"— | {oracle_difference:+.3f} (seed 0 only) |",
            "",
            "Oracle reachability did not improve the seed-matched distance control. "
            "Observed reachability was effectively tied with distance and less stable; "
            "rho was also effectively tied over only three seeds. Under the preregistered "
            "decision rule, the current analytical reachability prior is therefore "
            "redundant or unsuitable for this architecture. It is removed from the "
            "Stage 4 primary method and retained as a negative/unstable ablation.",
            "",
            "Fixed-team seed-level results and exact paired differences are archived in "
            "`outputs/stage4/stage42_statistics.json`.",
            "",
            "Negative or unstable observed results are retained rather than hidden.",
        ]
    )
    Path("reports/stage42_reachability_diagnostic.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
