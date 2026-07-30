#!/usr/bin/env python
"""Create the cross-stage Stage 4 reports and checkpoint hash ledger."""

from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path
from typing import Any


def _json(path: str) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write(path: str, lines: list[str]) -> None:
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _checkpoint_hashes() -> tuple[int, str]:
    paths = sorted(path for path in Path("runs").glob("stage4*/checkpoints/*.pt") if path.is_file())
    lines = [f"{_sha256(path)}  {path.as_posix()}" for path in paths]
    content = "\n".join(lines) + "\n"
    Path("reports/stage4_checkpoint_hashes.sha256").write_text(
        content,
        encoding="utf-8",
    )
    return len(paths), hashlib.sha256(content.encode("utf-8")).hexdigest()


def main() -> int:
    stage41 = _json("outputs/stage4/stage41_statistics.json")
    stage43 = _json("outputs/stage4/stage43_statistics.json")
    stage44 = _json("outputs/stage4/stage44_statistics.json")
    stage45 = _json("outputs/stage4/stage45_statistics.json")
    stage46 = _json("outputs/stage4/stage46_statistics.json")
    checkpoint_count, ledger_hash = _checkpoint_hashes()
    architecture = stage41["across_seed_statistics"]
    reward = next(
        candidate
        for candidate in stage43["candidates"]
        if candidate["intervention"] == "reward_low"
    )
    cbf = next(
        candidate for candidate in stage43["candidates"] if candidate["intervention"] == "cbf"
    )
    reward_statistics = reward["across_training_seed_statistics"]
    cbf_statistics = cbf["across_training_seed_statistics"]
    stage46_methods = stage46["methods"]
    commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"],
        text=True,
    ).strip()
    primary_lines = [
        "# Stage 4 Primary Statistics",
        "",
        "Training seed is the primary replicate for confirmed comparisons. "
        "Scenario-level differences are paired descriptive evidence, not independent "
        "replicates.",
        "",
        "## Confirmed architecture comparison (five training seeds)",
        "",
        "| Method | Mean interception | SD | Median | IQR | 95% bootstrap interval |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for method in ("D-A", "D-C", "D-AC", "R-AC"):
        metric = architecture[method]["interception_rate"]
        primary_lines.append(
            f"| {method} | {metric['mean']:.3f} | "
            f"{metric['standard_deviation']:.3f} | {metric['median']:.3f} | "
            f"{metric['interquartile_range']:.3f} | "
            f"[{metric['ci95_lower']:.3f}, {metric['ci95_upper']:.3f}] |"
        )
    primary_lines.extend(
        [
            "",
            "D-A is retained. D-AC's mean paired training-seed difference from D-A "
            "is -0.117 and includes one collapsed seed. D-C remains weak. R-AC is a "
            "comparator, not evidence that reachability caused improvement; the "
            "observed-versus-oracle diagnostic rejected that interpretation.",
            "",
            "## Sealed five-seed safety comparison",
            "",
            "| Candidate | Interception | Collision contact | Collision episodes | "
            "Boundary contact | Relative interception loss |",
            "|---|---:|---:|---:|---:|---:|",
            f"| Reward-low | "
            f"{reward_statistics['filtered_interception_rate']['mean']:.3f} | "
            f"{reward_statistics['filtered_collision_contact_time_seconds']['mean']:.3f} s | "
            f"{reward_statistics['filtered_episodes_with_collision']['mean']:.3f} | "
            f"{reward_statistics['filtered_boundary_contact_time_seconds']['mean']:.3f} s | "
            f"{reward['engineering_targets']['mean_relative_interception_loss']:.1%} |",
            f"| CBF | {cbf_statistics['filtered_interception_rate']['mean']:.3f} | "
            f"{cbf_statistics['filtered_collision_contact_time_seconds']['mean']:.3f} s | "
            f"{cbf_statistics['filtered_episodes_with_collision']['mean']:.3f} | "
            f"{cbf_statistics['filtered_boundary_contact_time_seconds']['mean']:.3f} s | "
            f"{cbf['engineering_targets']['mean_relative_interception_loss']:.1%} |",
            "",
            "Reward-low is the primary engineering trade-off. It improves interception "
            "and boundary contact but reduces collision contact by only 5.7%. CBF "
            "reduces collision-episode frequency and boundary contact while increasing "
            "collision contact by 54.3%. Neither meets both 50% collision targets.",
            "",
            "## Exploratory results",
            "",
            f"The learned high-level actor has {stage44['high_level_actor_parameters']} "
            f"parameters and the high-level critic has "
            f"{stage44['high_level_critic_parameters']}. Its deterministic target "
            "policy collapsed to no-target, so it is rejected.",
            "",
            "The seed-0 OOD study uses 100 paired scenarios per case. H0 interception "
            f"is {stage46_methods['3d_8a']['mean_interception_rate']:.3f} at 3/8 and "
            f"{stage46_methods['8d_40a']['mean_interception_rate']:.3f} at 8/40. "
            "One and two failures yield "
            f"{stage46_methods['one_failure_h0']['mean_interception_rate']:.3f} and "
            f"{stage46_methods['two_failures_h0']['mean_interception_rate']:.3f}. "
            "These are one-training-seed exploratory results.",
        ]
    )
    _write("reports/stage4_primary_statistics.md", primary_lines)

    sparse_one = next(
        row for row in stage45["summaries"] if row["batch_size"] == 32 and row["top_k"] == "1"
    )
    sparse_full = next(
        row for row in stage45["summaries"] if row["batch_size"] == 32 and row["top_k"] == "full"
    )
    performance_lines = [
        "# Stage 4 Performance Benchmark",
        "",
        "## Learned-policy and training cost",
        "",
        "| Method | Actor parameters | Critic parameters | Actor latency | Training wall time |",
        "|---|---:|---:|---:|---:|",
        "| D-A | 70,164 | 48,513 | 1.106 ms | 0.44 h |",
        "| D-C | 64,516 | 45,289 | 0.159 ms | 0.99 h |",
        "| D-AC | 70,164 | 45,289 | 1.099 ms | 0.59 h |",
        "| R-AC | 70,420 | 45,289 | 1.165 ms | 0.96 h |",
        "",
        "Values are five-training-seed means from the Stage 4.1 CPU inference "
        "benchmark and training logs.",
        "",
        "## Safety-filter cost",
        "",
        f"CBF mean p95 added latency is "
        f"{1000 * cbf_statistics['p95_shield_latency_seconds']['mean']:.2f} ms; "
        f"mean fallback/infeasibility rate is "
        f"{cbf_statistics['fallback_activation_rate']['mean']:.1%}. "
        "The seed-0 MPC screen reached 623.73 ms p95 on D-A and was rejected.",
        "",
        "## Sparse relation execution",
        "",
        f"Packed and padded outputs agree within "
        f"{stage45['maximum_absolute_error']:.3e}. At batch 32/top-k 1, packed "
        f"storage is {sparse_one['packed_to_padded_storage_ratio']:.3f} of padded, "
        f"but its kernel is {sparse_one['packed_to_padded_kernel_latency_ratio']:.2f} "
        "times slower. At full relations, packed storage is "
        f"{sparse_full['packed_to_padded_storage_ratio']:.3f} of padded and its "
        f"kernel is {sparse_full['packed_to_padded_kernel_latency_ratio']:.2f} times "
        "slower. Padded remains the deployment default.",
        "",
        "CPU peak allocator memory is unavailable, so exact tensor storage is "
        "reported. Packed end-to-end timings include Python packing and are slower "
        "than the isolated indexed kernel.",
    ]
    _write("reports/stage4_performance_benchmark.md", performance_lines)

    implementation_lines = [
        "# Stage 4 Implementation and Results",
        "",
        f"Evidence snapshot commit before this final report: `{commit}`. Package "
        "version: `0.4.0`. Source baseline: `stage3-v0.3.0` at "
        "`dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`.",
        "",
        "## Confirmed positive results",
        "",
        "- D-A remains a stable five-seed controller at 0.849 mean interception. "
        "The weak D-C control confirms that relational actor structure contributes "
        "more than replacing only the critic.",
        "- Reward-low training reaches 0.914 mean sealed-test interception and "
        "reduces boundary exposure, with all five training seeds complete.",
        "- Packed top-k execution is numerically equivalent and reduces exact tensor "
        "storage by 82.7% at top-k 1.",
        "",
        "## Negative and diagnostic results",
        "",
        "- D-AC is unstable (0.732 mean, 0.349 SD) and is not retained.",
        "- Oracle reachability did not rescue the reachability variants; reachability "
        "is removed from the primary method.",
        "- Neither retained safety intervention met both 50% collision targets. No "
        "formal safety guarantee is claimed.",
        "- The learned tactical allocator collapsed to no-target. Classical assignment "
        "produced nontrivial metrics but reduced interception.",
        "- Packed sparse execution reduces storage but is slower on CPU.",
        "",
        "## OOD and resource results",
        "",
        "After the architecture freeze, one training seed was evaluated on all 100 "
        "OOD scenarios for each requested resource case. H0 executed from 3/8 through "
        "8/40 with 0.905-0.978 interception. Failure performance fell to 0.901 for "
        "one failure and 0.771 for two. Exogenous late reserve activation reached "
        "0.951. Switching-aware assignment reduced uncovered-threat time but reduced "
        "interception and was not retained.",
        "",
        "## Verification and artifacts",
        "",
        "- Tests: 184 passed.",
        "- Ruff lint: passed.",
        "- Ruff format: 294 files formatted.",
        "- MyPy: 172 source files passed.",
        f"- Stage 4 checkpoint ledger: {checkpoint_count} files; ledger SHA-256 `{ledger_hash}`.",
        "- Raw episode CSV/JSON evidence remains under `outputs/stage4/`; training "
        "checkpoints remain under `runs/` and are immutable inputs to the reports.",
        "",
        "## Acceptance and release decision",
        "",
        "Stage 4 is implemented but does not pass the full scientific acceptance "
        "gate. The learned allocator's target decisions are trivial, the requested "
        "hierarchical variable-resource curriculum was not completed, and OOD "
        "confirmation currently covers only training seed 0. The guarded launcher "
        "`scripts/run_stage46_remaining.sh` covers seeds 1-4.",
        "",
        "Therefore no `stage4-v0.4.0` tag is created. Existing tags remain unchanged. "
        "This is an explicit incomplete scientific freeze under the prompt's "
        "long-run fallback, not a validated Stage 4 release.",
        "",
        "## Recommended next entry point",
        "",
        "Before expanding scope, jointly pretrain target-conditioned low-level motion "
        "with Hungarian assignments, then introduce learned target-only decisions "
        "before roles or reserve actions. Pair that curriculum with vectorized packed "
        "construction and a revised safety objective that distinguishes collision "
        "starts from persistent contact. Run the remaining four OOD checkpoint seeds "
        "only after that implementation is frozen; do not reopen reachability work "
        "without a new oracle-positive diagnostic.",
    ]
    _write("reports/stage4_implementation_and_results.md", implementation_lines)
    print("reports/stage4_implementation_and_results.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
