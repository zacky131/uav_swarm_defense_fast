#!/usr/bin/env python
"""Append two learned-relation baselines to frozen Table 15 artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPOSITORY_ROOT / "src"))

from uav_swarm_defense.evaluation.statistics import descriptive_statistics  # noqa: E402

METHODS = {
    "MAGAT-inspired PPO": "stage3_magat_inspired_final_seed{seed}__best_mission",
    "CASEC-inspired sparse PPO": "stage3_casec_inspired_final_seed{seed}__best_mission",
}
METRICS = (
    "interception_rate",
    "penetrations",
    "perfect_defense",
    "deterministic_policy_return",
    "mean_interception_time",
    "unique_collision_events",
    "collision_pair_steps",
    "collision_contact_time_seconds",
    "episodes_with_collision",
    "minimum_defender_defender_separation",
    "boundary_entry_events",
    "boundary_contact_time_seconds",
    "total_energy_consumed",
    "mean_actor_inference_seconds",
)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _number(value: str) -> float:
    """Decode numeric and CSV-serialized Boolean episode metrics."""
    if value == "True":
        return 1.0
    if value == "False":
        return 0.0
    return float(value)


def _decimal(value: Any, places: int) -> str:
    """Format numeric values regardless of whether CSV retained them as strings."""
    return f"{_number(str(value)):.{places}f}"


def _summaries(rows: list[dict[str, str]], expected_episodes: int) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for method, pattern in METHODS.items():
        seed_metrics: dict[int, dict[str, float]] = {}
        for seed in range(5):
            selected = [row for row in rows if row["policy"] == pattern.format(seed=seed)]
            if len(selected) != expected_episodes:
                raise ValueError(
                    f"expected {expected_episodes} frozen-test episodes for {method} seed {seed}; got {len(selected)}"
                )
            seed_metrics[seed] = {
                metric: float(np.mean([_number(row[metric]) for row in selected]))
                for metric in METRICS
            }
        across = {
            metric: descriptive_statistics(
                [seed_metrics[seed][metric] for seed in range(5)],
                resamples=10_000,
                seed=740 + index,
            )
            for index, metric in enumerate(METRICS)
        }
        result[method] = {"seed_metrics": seed_metrics, "across_training_seeds": across}
    return result


def _parameter_count(method_key: str, seed: int = 0) -> int:
    manifest = (
        REPOSITORY_ROOT
        / "runs"
        / f"stage3_{method_key}_inspired_final_seed{seed}"
        / "manifest.json"
    )
    return int(json.loads(manifest.read_text(encoding="utf-8"))["actor_parameter_count"])


def _primary_row(method: str, summary: dict[str, Any]) -> dict[str, Any]:
    across = summary["across_training_seeds"]
    return {
        "interception_ci95_lower": across["interception_rate"]["ci95_lower"],
        "interception_ci95_upper": across["interception_rate"]["ci95_upper"],
        "interception_mean": across["interception_rate"]["mean"],
        "mean_interception_time": across["mean_interception_time"]["mean"],
        "method": method,
        "penetrations": across["penetrations"]["mean"],
        "perfect_defense": across["perfect_defense"]["mean"],
        "return": across["deterministic_policy_return"]["mean"],
        "training_seeds": 5,
    }


def _markdown(rows: list[dict[str, Any]]) -> str:
    fields = list(rows[0])
    lines = ["| " + " | ".join(fields) + " |", "| " + " | ".join("---" for _ in fields) + " |"]
    for row in rows:
        values = [
            f"{row[field]:.4g}" if isinstance(row[field], float) else str(row[field])
            for field in fields
        ]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def _latex(rows: list[dict[str, Any]], caption: str, label: str) -> str:
    lines = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{caption}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{lrrrrrrrr}",
        "\\toprule",
        "Method & Seeds & Interception & CI low & CI high & Penetrations & Perfect & Return & Time \\\\",
        "\\midrule",
    ]
    for row in rows:
        name = str(row["method"]).replace("_", "\\_")
        lines.append(
            f"{name} & {row['training_seeds']} & {_decimal(row['interception_mean'], 3)} & "
            f"{_decimal(row['interception_ci95_lower'], 3)} & "
            f"{_decimal(row['interception_ci95_upper'], 3)} & "
            f"{_decimal(row['penetrations'], 2)} & {_decimal(row['perfect_defense'], 3)} & "
            f"{_decimal(row['return'], 2)} & {_decimal(row['mean_interception_time'], 2)} \\\\"
        )
    lines.extend(("\\bottomrule", "\\end{tabular}}", "\\end{table*}"))
    return "\n".join(lines) + "\n"


def _preview(rows: list[dict[str, Any]], output: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    labels = ["Method", "n", "Interception [95% CI]", "Penetrations", "Perfect"]
    cells = [
        [
            row["method"],
            row["training_seeds"],
            f"{_decimal(row['interception_mean'], 3)} "
            f"[{_decimal(row['interception_ci95_lower'], 3)}, "
            f"{_decimal(row['interception_ci95_upper'], 3)}]",
            _decimal(row["penetrations"], 2),
            _decimal(row["perfect_defense"], 3),
        ]
        for row in rows
    ]
    figure, axis = plt.subplots(figsize=(12, 0.46 * len(rows) + 1.6))
    axis.axis("off")
    table = axis.table(cellText=cells, colLabels=labels, loc="center", cellLoc="center")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.3)
    figure.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input", default="outputs/stage3/magat_casec_extension/paired_episode_metrics.csv"
    )
    parser.add_argument("--output", default="reports/magat_casec_comparison")
    parser.add_argument("--expected-episodes", type=int, default=100)
    args = parser.parse_args()
    source = REPOSITORY_ROOT / args.input
    output = REPOSITORY_ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    summaries = _summaries(_read_csv(source), args.expected_episodes)
    for method, method_key in (
        ("MAGAT-inspired PPO", "magat"),
        ("CASEC-inspired sparse PPO", "casec"),
    ):
        summaries[method]["actor_parameter_count"] = _parameter_count(method_key)
    (output / "magat_casec_statistics.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8"
    )
    existing = _read_csv(REPOSITORY_ROOT / "paper/tables/primary_results.csv")
    if any(row["method"] in METHODS for row in existing):
        raise ValueError("frozen source table already contains a new-baseline row")
    appended = [*existing, *(_primary_row(method, summaries[method]) for method in METHODS)]
    _write_csv(output / "table15_with_magat_casec.csv", appended)
    (output / "table15_with_magat_casec.md").write_text(_markdown(appended), encoding="utf-8")
    (output / "table15_with_magat_casec.tex").write_text(
        _latex(
            appended,
            "Frozen common-test results with two learned graph baselines.",
            "tab:primary-magat-casec",
        ),
        encoding="utf-8",
    )
    focused_names = {"DeepSets", "Reachability top-k", "Distance relation", *METHODS}
    focused = [row for row in appended if row["method"] in focused_names]
    _write_csv(output / "focused_learned_graph_comparison.csv", focused)
    (output / "focused_learned_graph_comparison.md").write_text(
        _markdown(focused), encoding="utf-8"
    )
    (output / "focused_learned_graph_comparison.tex").write_text(
        _latex(focused, "Focused learned-relation comparison.", "tab:focused-learned-relations"),
        encoding="utf-8",
    )
    _preview(appended, output / "table15_with_magat_casec.png")
    _preview(focused, output / "focused_learned_graph_comparison.png")
    print(
        json.dumps({"status": "complete", "rows": len(appended), "output": str(output)}, indent=2)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
