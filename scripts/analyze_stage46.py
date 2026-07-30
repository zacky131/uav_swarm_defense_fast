#!/usr/bin/env python
"""Report the frozen Stage 4.6 OOD resource evaluation."""

from __future__ import annotations

import json
from pathlib import Path


def main() -> int:
    source = Path("outputs/stage4/variable_resources_ood_seed0/comparison_summary.json")
    receipt = Path("reports/stage46_ood_access.json")
    if not source.is_file() or not receipt.is_file():
        raise FileNotFoundError("Stage 4.6 seed-0 OOD evidence is incomplete")
    rows = json.loads(source.read_text(encoding="utf-8"))
    by_case = {row["case"]: row for row in rows}
    required = {
        "3d_8a",
        "4d_12a",
        "5d_16a",
        "6d_24a",
        "8d_40a",
        "one_failure_h0",
        "one_failure_switching",
        "two_failures_h0",
        "two_failures_switching",
        "late_reserve_activation",
    }
    if set(by_case) != required:
        raise ValueError("Stage 4.6 result matrix is incomplete")
    result = {
        "partition": "stage4_ood_test_seeds",
        "training_seed_count": 1,
        "scenario_count_per_case": 100,
        "exploratory_only": True,
        "architecture_selected_before_ood": True,
        "fixed_maximum_capacities": {"defenders": 8, "attackers": 40},
        "methods": by_case,
        "decision": {
            "retained_controller": "H0_reward_low_distance_relation",
            "switching_assignment_retained": False,
            "hierarchical_generalization_claim": False,
            "reason": (
                "The capacity-invariant H0 actor transferred across all tested masks, "
                "but failure robustness degraded and switching-aware assignments "
                "reduced uncovered-threat time at a substantial interception cost."
            ),
        },
    }
    Path("outputs/stage4/stage46_statistics.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Stage 4.6 Variable-Resource and Robustness Evaluation",
        "",
        "The entire architecture and resource matrix were frozen before the OOD "
        "partition was opened. These are 100-scenario results from one frozen "
        "training seed (seed 0), so they are exploratory OOD evidence rather than "
        "a multi-training-seed confirmation. Every case uses fixed maximum capacities "
        "of 8 defenders and 40 attackers with masks controlling active/scheduled "
        "populations.",
        "",
        "The learned hierarchy was rejected in Stage 4.4. Consequently, this section "
        "evaluates zero-shot capacity transfer of H0, the retained continuous "
        "distance-relation controller. It does not support a hierarchical "
        "generalization claim.",
        "",
        "| Case | Method | Interception | Interceptions / mean active defender | "
        "Energy / interception | Active-defender time | Reserve usage | "
        "Uncovered-threat time | Reassignment latency |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    order = (
        "3d_8a",
        "4d_12a",
        "5d_16a",
        "6d_24a",
        "8d_40a",
        "one_failure_h0",
        "one_failure_switching",
        "two_failures_h0",
        "two_failures_switching",
        "late_reserve_activation",
    )
    for name in order:
        row = by_case[name]
        latency = row["mean_reassignment_latency"]
        latency_text = "N/A" if latency is None else f"{float(latency):.3f} s"
        lines.append(
            f"| {name} | {row['method']} | "
            f"{row['mean_interception_rate']:.3f} | "
            f"{row['mean_interception_per_active_defender']:.3f} | "
            f"{row['mean_energy_per_interception']:.4f} | "
            f"{row['mean_active_defender_time']:.1f} | "
            f"{row['mean_reserve_usage_time']:.1f} | "
            f"{row['mean_uncovered_threat_time']:.1f} | {latency_text} |"
        )
    lines.extend(
        [
            "",
            "## Findings",
            "",
            "Across the five no-failure population cases, H0 interception ranged from "
            "0.905 (3/8) to 0.978 (5/16 and 8/40). This demonstrates execution and "
            "promising zero-shot behavior at the tested 8/40 capacity; it does not "
            "establish unrestricted scalability.",
            "",
            "Relative to the paired 4/12 H0 result (0.952), one failure reduced "
            "interception to 0.901 and two sequential failures reduced it to 0.771. "
            "Late reserve activation recovered 0.951 interception and used 42.3 "
            "defender-seconds of reserve capacity, but this activation was an "
            "exogenous scenario event rather than a learned deployment decision.",
            "",
            "Switching-aware Hungarian assignment reduced uncovered-threat time from "
            "35.3 to 7.1 defender-independent threat-seconds in the one-failure case "
            "and from 55.3 to 23.2 in the two-failure case. It also reduced "
            "interception to 0.757 and 0.612, respectively, so it is not retained. "
            "Reassignment opportunities were sparse at the fixed failure instants: "
            "0.08 per episode for one failure and 0.40 for two failures. Among recorded "
            "two-failure reassignments, mean latency was 2.077 seconds; the one-failure "
            "mean of zero seconds reflects only immediate successful cases.",
            "",
            "## Limitations",
            "",
            "- Only training seed 0 was run over the full OOD scenario partition. "
            "Seeds 1-4 remain as an executable guarded matrix.",
            "- The Stage 4 hierarchical training distribution (3-6 active defenders, "
            "8-24 attackers, 0-1 failures) was specified but not trained after the "
            "allocator failed its development retention gate.",
            "- Population cases use uniform OOD spawning and fixed 8/40 tensor "
            "capacities; they are not directly comparable to the original multi-wave "
            "training metric.",
            "- H0 has no discrete assignments, so reassignment latency is undefined. "
            "The switching baseline supplies that diagnostic but is weaker in mission "
            "performance.",
        ]
    )
    Path("reports/stage46_variable_resource_generalization.md").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    print("reports/stage46_variable_resource_generalization.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
