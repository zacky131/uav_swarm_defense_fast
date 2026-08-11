"""Inventory local artifacts used by the Stage 3 paper and five-seed completion."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from common import sha256, write_json

REQUIRED = [
    "outputs/stage3/stage3_primary_statistics.json",
    "outputs/stage3/five_seed_extension/paired_episode_metrics.csv",
    "outputs/stage3/five_seed_completion/paired_episode_metrics.csv",
    "outputs/stage3/five_seed_completion/stage3_primary_statistics.json",
    "outputs/stage3/five_seed_completion/validation_summary.json",
    "outputs/stage3/five_seed_completion/merge_manifest.json",
    "outputs/stage3/ood_summary.json",
    "outputs/stage3/phase1_development/comparison_summary.json",
    "outputs/stage3/sealed_primary/paired_episode_metrics.csv",
    "outputs/stage3/sealed_primary/comparison_summary.json",
    "outputs/stage3/performance/g2_relation_distance.json",
    "outputs/stage3/performance/s1_deepsets.json",
    "outputs/stage3/performance/g4_reachability.json",
    "reports/stage3_primary_statistics.md",
    "reports/stage3_generalization.md",
    "reports/stage3_performance_benchmark.md",
    "reports/stage3_preflight_audit.md",
    "reports/stage3_checkpoint_hashes.sha256",
    "reports/magat_casec_baseline_audit.md",
    "reports/magat_casec_comparison/magat_casec_statistics.json",
    "outputs/stage3/magat_casec_extension/paired_episode_metrics.csv",
    "runs/stage3_relation_distance_final_seed0/resolved_environment_config.yaml",
    "runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml",
    "runs/stage3_relation_distance_final_seed0/manifest.json",
    "configs/evaluation/stage3_validation_seeds.json",
    "configs/evaluation/stage3_sealed_test_seeds.json",
    "configs/evaluation/stage3_ood_test_seeds.json",
    "configs/kbs_canonical_protocol.yaml",
    "outputs/kbs/performance/deepsets.json",
    "outputs/kbs/performance/distance.json",
    "outputs/kbs/performance/magat.json",
    "outputs/kbs/performance/casec.json",
    "reports/kbs_missing_links_audit.md",
    "reports/kbs_training_stability_analysis.md",
    "reports/kbs_training_stability_summary.csv",
    "reports/kbs_computational_comparison.md",
]

OPTIONAL = [
    "paper/manuscript_relation_graph_uav_defense_draft.tex",
    "paper/references_draft.bib",
    "reports/stage4b_implementation_and_results.md",
    "reports/stage4c_implementation_and_results.md",
    "outputs/stage3/sparsity/sparsity_summary.json",
    "outputs/kbs/common_test/paired_episode_metrics.csv",
    "outputs/kbs/ood/ood_population_3d8a/magat/paired_episode_metrics.csv",
    "outputs/kbs/ood/ood_population_3d8a/casec/paired_episode_metrics.csv",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repository-root", default=".")
    parser.add_argument("--output", required=True)
    parser.add_argument("--report", required=True)
    args = parser.parse_args()
    root = Path(args.repository_root).resolve()
    records = []
    for role, paths in (("required", REQUIRED), ("optional", OPTIONAL)):
        for relative in paths:
            path = root / relative
            records.append(
                {
                    "role": role,
                    "path": relative,
                    "exists": path.is_file(),
                    "bytes": path.stat().st_size if path.is_file() else None,
                    "sha256": sha256(path) if path.is_file() else None,
                }
            )
    inventory = {
        "repository_root": root.as_posix(),
        "source_tag": "stage3-v0.3.0",
        "source_commit": subprocess.run(
            ["git", "rev-list", "-n", "1", "stage3-v0.3.0"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "paper_implementation_base_commit": "464f177d7f44fdcb42c01fbb3e629e7f8297fc88",
        "training_or_evaluation_launched": False,
        "access_receipt": {
            "mode": "read-only inventory of pre-existing frozen artifacts",
            "sealed_primary_source": (
                "outputs/stage3/five_seed_completion/stage3_primary_statistics.json"
            ),
            "original_frozen_source": "outputs/stage3/stage3_primary_statistics.json",
            "completion_status": "post-hoc seeds 3--4 for three exploratory controls",
            "ood_source": "outputs/stage3/ood_summary.json",
        },
        "records": records,
    }
    write_json(Path(args.output), inventory)
    missing_required = [
        row["path"] for row in records if row["role"] == "required" and not row["exists"]
    ]
    lines = [
        "# Paper Artifact Inventory",
        "",
        (
            "This inventory was produced by read-only filesystem inspection after the post-hoc "
            "five-seed completion. The inventory command itself trained or evaluated no policy."
        ),
        "",
        "| Role | Path | Status | Bytes | SHA-256 |",
        "|---|---|---:|---:|---|",
    ]
    for row in records:
        lines.append(
            f"| {row['role']} | `{row['path']}` | "
            f"{'found' if row['exists'] else 'MISSING'} | "
            f"{row['bytes'] if row['bytes'] is not None else '—'} | "
            f"`{row['sha256'] or '—'}` |"
        )
    lines.extend(
        [
            "",
            "## Missing required artifacts",
            "",
            *(f"- `{path}`" for path in missing_required),
        ]
    )
    if not missing_required:
        lines.append("- None.")
    report = Path(args.report)
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"records": len(records), "missing_required": missing_required}, indent=2))
    return 1 if missing_required else 0


if __name__ == "__main__":
    raise SystemExit(main())
