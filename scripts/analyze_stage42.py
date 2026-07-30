#!/usr/bin/env python
"""Render the observed/oracle reachability diagnostic report."""

from __future__ import annotations

import json
from pathlib import Path

from run_stage42_training import VARIANTS


def main() -> int:
    comparison_path = Path("outputs/stage4/stage42_validation/comparison_summary.json")
    diagnostic_path = Path("outputs/stage4/reachability_diagnostic/diagnostic_manifest.json")
    if not comparison_path.is_file() or not diagnostic_path.is_file():
        raise FileNotFoundError("Stage 4.2 validation and feature diagnostics are required")
    comparison = json.loads(comparison_path.read_text(encoding="utf-8"))
    diagnostic = json.loads(diagnostic_path.read_text(encoding="utf-8"))
    by_policy = {row["policy"]: row for row in comparison}
    names = {
        "distance": "stage3_relation_distance_final_seed0__best_mission",
        **{variant: f"stage4_reach_{variant}_final_seed0__best_mission" for variant in VARIANTS},
    }
    results = {name: by_policy[policy] for name, policy in names.items()}
    ranked = sorted(
        VARIANTS,
        key=lambda variant: results[variant]["mean_interception_rate"],
        reverse=True,
    )
    retained = ranked[:2]
    output = {
        "selection_partition": "stage4_validation_seeds",
        "seed0_results": results,
        "retained_observed_variants": retained,
        "oracle_diagnostic": next(
            item for item in diagnostic["manifests"] if item["variant"] == "oracle"
        ),
        "oracle_policy_performance_available": False,
        "decision_status": (
            "observed ablations complete; oracle policy experiment remains "
            "diagnostic-only and incomplete"
        ),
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
        "training manifests.",
        "",
        "| Variant | Mean interception | Collision contact (s) | Boundary contact (s) |",
        "|---|---:|---:|---:|",
    ]
    for variant in ("distance", *VARIANTS):
        result = results[variant]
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
            "The oracle computation path is verified and its manifest records "
            "`oracle_features: true`, `deployment_allowed: false`, and "
            "`ground_truth_simulator_state`. A policy-performance oracle experiment "
            "is not reported because the deployed actor interface intentionally cannot "
            "receive simulator truth. Therefore Stage 4 cannot conclude whether oracle "
            "reachability would rescue the prior, and no reachability-superiority claim "
            "is made.",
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
