"""Append provenance for KBS tables and figures to the paper source manifest."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

OOD_CONFIGS = (
    "ood_population_3d8a",
    "ood_population_5d16a",
    "ood_population_6d24a",
    "ood_population_8d40a",
    "ood_dynamics",
    "ood_attacker_strategies",
    "ood_sector_concentration",
    "ood_staggered_decoys_robustness",
)

TABLE_SOURCES = {
    "kbs_controlled_representation": "paper/generated/paper_numbers.json",
    "kbs_actor_critic_factorial": "paper/generated/paper_numbers.json",
    "kbs_ood_generalization": "outputs/stage3/ood_summary.json",
    "kbs_ood_with_uncertainty": "outputs/stage3/ood_summary.json",
}
PERFORMANCE_SOURCES = {
    "DeepSets": "outputs/kbs/performance/deepsets.json",
    "Distance Relation": "outputs/kbs/performance/distance.json",
    "MAGAT-inspired PPO": "outputs/kbs/performance/magat.json",
    "CASEC-inspired sparse PPO": "outputs/kbs/performance/casec.json",
}
FIGURE_SOURCES = {
    "kbs_relational_knowledge_taxonomy": ("configs/kbs_canonical_protocol.yaml",),
    "kbs_curriculum_matched_performance": (
        "paper/generated/paper_numbers.json",
        "outputs/kbs/common_test/paired_episode_metrics.csv",
    ),
    "kbs_geometry_only_comparison": (
        "paper/generated/paper_numbers.json",
        "outputs/kbs/common_test/paired_episode_metrics.csv",
    ),
    "kbs_actor_critic_factorial": (
        "paper/generated/paper_numbers.json",
        "outputs/kbs/common_test/paired_episode_metrics.csv",
    ),
    "kbs_training_stability": (
        "runs/stage3_relation_distance_final_seed0/training_metrics.csv",
        "runs/stage3_magat_inspired_final_seed0/training_metrics.csv",
        "runs/stage3_casec_inspired_final_seed0/training_metrics.csv",
    ),
    "kbs_ood_heatmap": (
        "outputs/stage3/ood_summary.json",
        *(
            f"outputs/kbs/ood/{config}/{method}/paired_episode_metrics.csv"
            for config in OOD_CONFIGS
            for method in ("magat", "casec")
        ),
    ),
    "kbs_mission_safety_tradeoff": ("paper/generated/paper_numbers.json",),
    "kbs_mission_safety_seed_scatter": (
        "outputs/stage3/five_seed_completion/paired_episode_metrics.csv",
        "outputs/stage3/magat_casec_extension/paired_episode_metrics.csv",
        "outputs/kbs/common_test/paired_episode_metrics.csv",
    ),
    "kbs_ood_paired_differences": (
        "outputs/stage3/ood_summary.json",
        *(f"outputs/kbs/ood/{config}/magat/paired_episode_metrics.csv" for config in OOD_CONFIGS),
        *(f"outputs/kbs/ood/{config}/casec/paired_episode_metrics.csv" for config in OOD_CONFIGS),
    ),
    "kbs_selector_diagnostics": (
        *(f"runs/stage3_magat_inspired_final_seed{seed}/training_metrics.csv" for seed in range(5)),
        *(f"runs/stage3_casec_inspired_final_seed{seed}/training_metrics.csv" for seed in range(5)),
    ),
    "kbs_computational_comparison": (
        "outputs/kbs/performance/deepsets.json",
        "outputs/kbs/performance/distance.json",
        "outputs/kbs/performance/magat.json",
        "outputs/kbs/performance/casec.json",
    ),
}

OOD_COLUMNS = dict(
    zip(
        ("3/8", "5/16", "6/24", "8/40", "dynamics", "strategy", "sector", "observation"),
        OOD_CONFIGS,
        strict=True,
    )
)


def _numeric(value: str) -> int | float | None:
    try:
        number = float(value)
    except ValueError:
        return None
    return int(number) if number.is_integer() else number


def _method(row: dict[str, str]) -> str:
    return row.get("method") or row.get("cell") or "Distance relation"


def _source(stem: str, row: dict[str, str], column: str) -> str:
    if stem == "kbs_computational_cost":
        if column == "rollout_env_steps_s":
            return "reports/kbs_computational_comparison.md"
        return PERFORMANCE_SOURCES[_method(row)]
    if stem == "kbs_controlled_representation" and _method(row) in {
        "Flat-M2-Curriculum-Matched",
        "Distance without derived threat features",
    }:
        return "outputs/kbs/common_test/paired_episode_metrics.csv"
    if stem == "kbs_actor_critic_factorial" and _method(row) in {
        "Flat + M2",
        "Distance + GraphCritic",
    }:
        return "outputs/kbs/common_test/paired_episode_metrics.csv"
    if stem == "kbs_ood_generalization" and _method(row) in {"MAGAT", "CASEC"}:
        config = OOD_COLUMNS[column]
        method = _method(row).lower()
        return f"outputs/kbs/ood/{config}/{method}/paired_episode_metrics.csv"
    if stem == "kbs_ood_with_uncertainty" and _method(row) in {
        "MAGAT-inspired PPO",
        "CASEC-inspired sparse PPO",
    }:
        labels = dict(zip(OOD_COLUMNS, OOD_CONFIGS, strict=True))
        labels["dynamics/waves"] = "ood_dynamics"
        labels["strategy shift"] = "ood_attacker_strategies"
        labels["observation"] = "ood_staggered_decoys_robustness"
        slug = "magat" if _method(row).startswith("MAGAT") else "casec"
        return f"outputs/kbs/ood/{labels[row['condition']]}/{slug}/paired_episode_metrics.csv"
    return TABLE_SOURCES[stem]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--paper-dir", default="paper")
    args = parser.parse_args()
    manifest_path = Path(args.manifest)
    payload: dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries: list[dict[str, Any]] = payload["entries"]
    entries[:] = [
        entry for entry in entries if not str(entry.get("key", "")).startswith("kbs.registered.")
    ]
    paper = Path(args.paper_dir)
    registered = 0
    for stem in (*TABLE_SOURCES, "kbs_computational_cost"):
        csv_path = paper / "tables" / f"{stem}.csv"
        with csv_path.open(newline="", encoding="utf-8") as stream:
            rows = list(csv.DictReader(stream))
        for row_index, row in enumerate(rows):
            for column, raw_value in row.items():
                value = _numeric(raw_value)
                if value is None:
                    continue
                entries.append(
                    {
                        "key": f"kbs.registered.table.{stem}.{row_index}.{column}",
                        "metric": column,
                        "method": _method(row),
                        "training_seed": "five-seed aggregate or benchmark",
                        "evaluation_partition": "KBS controlled artifact",
                        "source_file": _source(stem, row, column),
                        "source_column_or_key": f"generated row {row_index}/{column}",
                        "aggregation_rule": "deterministic KBS generator; displayed precision",
                        "generated_artifact": f"paper/tables/{stem}.tex",
                        "value": value,
                    }
                )
                registered += 1
    for stem, sources in FIGURE_SOURCES.items():
        for source_index, source in enumerate(sources):
            entries.append(
                {
                    "key": f"kbs.registered.figure.{stem}.{source_index}",
                    "metric": "figure source series",
                    "method": "Distance relation",
                    "training_seed": "as specified by source artifact",
                    "evaluation_partition": "KBS controlled artifact",
                    "source_file": source,
                    "source_column_or_key": "see figure generator",
                    "aggregation_rule": "deterministic visualization of available frozen artifacts",
                    "generated_artifact": f"paper/figures/{stem}.pdf",
                    "value": "registered",
                }
            )
            registered += 1
    manifest_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"registered_entries": registered}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
