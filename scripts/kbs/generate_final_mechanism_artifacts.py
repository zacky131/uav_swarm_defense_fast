"""Generate verified statistics, Table 7, and result-dependent manuscript text."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from scripts.kbs.common import ROOT, load_seeds
from scripts.kbs.final_mechanism_ablations_common import (
    METHODS,
    OUTPUT_ROOT,
    TRAINING_SEEDS,
    complete_or_absent,
    partition_definition,
    require_checkpoint_freeze,
    require_protocol_freeze,
)
from uav_swarm_defense.evaluation.statistics import descriptive_statistics, paired_statistics

REPORT_DIR = ROOT / "reports"
TABLE_DIR = ROOT / "paper/tables"
FIGURE_STEM = ROOT / "paper/figures/kbs_same_scenario_relational_edges"
MANUSCRIPT = ROOT / "paper/manuscript_rev1.tex"


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty artifact {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, title: str, rows: list[dict[str, Any]]) -> None:
    fields = list(rows[0])
    lines = [
        f"# {title}",
        "",
        "Training seed is the inferential replicate; episode rows are averaged within seed.",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "|".join("---" for _ in fields) + "|",
        *("| " + " | ".join(str(row[field]) for field in fields) + " |" for row in rows),
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _canonical_directory(partition: str, seed: int) -> Path:
    root = (
        ROOT / "outputs/kbs_final_strengthening/topk_common"
        if partition == "common"
        else ROOT / "outputs/kbs_final_strengthening/topk_confirmatory"
    )
    return root / f"k1_seed{seed}"


def _seed_means(method: str, partition: str) -> list[float]:
    _, seed_path, label = partition_definition(partition)
    episode_seeds = load_seeds(seed_path)
    values = []
    for seed in TRAINING_SEEDS:
        directory = (
            _canonical_directory(label, seed)
            if method == "canonical_k1"
            else OUTPUT_ROOT / label / f"{method}_seed{seed}"
        )
        rows = complete_or_absent(directory, episode_seeds)
        if rows is None:
            raise RuntimeError(f"required evaluation is absent: {directory}")
        values.append(float(np.mean([float(row["interception_rate"]) for row in rows])))
    return values


def _summary(method: str, partition: str, values: list[float]) -> dict[str, Any]:
    stats = descriptive_statistics(values, resamples=10_000, seed=81_000 + len(method) * 17)
    return {
        "method": method,
        "partition": partition,
        **{f"seed_{seed}": f"{value:.9f}" for seed, value in enumerate(values)},
        "mean": f"{stats['mean']:.9f}",
        "sample_sd": f"{stats['standard_deviation']:.9f}",
        "median": f"{stats['median']:.9f}",
        "iqr": f"{stats['interquartile_range']:.9f}",
    }


def generate_statistics() -> dict[str, Any]:
    """Require all evaluations and generate seed-level and paired statistics."""
    require_protocol_freeze()
    require_checkpoint_freeze()
    all_values: dict[str, dict[str, list[float]]] = {}
    summary_rows = []
    for method in ("canonical_k1", *METHODS):
        all_values[method] = {}
        for partition in ("common", "bank"):
            values = _seed_means(method, partition)
            all_values[method][partition] = values
            summary_rows.append(_summary(method, partition, values))
    random_rows = [row for row in summary_rows if row["method"] == "random_k1"]
    shared_rows = [row for row in summary_rows if row["method"] == "untyped_k1"]
    _write_csv(REPORT_DIR / "kbs_random_k1_results.csv", random_rows)
    _write_markdown(REPORT_DIR / "kbs_random_k1_results.md", "Random-k1 results", random_rows)
    _write_csv(REPORT_DIR / "kbs_untyped_k1_results.csv", shared_rows)
    _write_markdown(
        REPORT_DIR / "kbs_untyped_k1_results.md", "Shared-message k1 results", shared_rows
    )
    comparison_rows: list[dict[str, Any]] = []
    for method in METHODS:
        for partition in ("common", "bank"):
            canonical = all_values["canonical_k1"][partition]
            ablation = all_values[method][partition]
            effect = paired_statistics(
                ablation,
                canonical,
                resamples=10_000,
                seed=82_000 + len(method) * 31 + len(partition),
            )
            comparison_rows.append(
                {
                    "comparison": f"canonical_k1_minus_{method}",
                    "partition": partition,
                    **{
                        f"seed_{seed}_difference": f"{canonical[seed] - ablation[seed]:.9f}"
                        for seed in TRAINING_SEEDS
                    },
                    "mean_paired_difference": f"{effect['difference_mean']:.9f}",
                    "bootstrap_ci95_lower": f"{effect['difference_ci95_lower']:.9f}",
                    "bootstrap_ci95_upper": f"{effect['difference_ci95_upper']:.9f}",
                }
            )
    _write_csv(REPORT_DIR / "kbs_final_mechanism_statistics.csv", comparison_rows)
    _write_markdown(
        REPORT_DIR / "kbs_final_mechanism_statistics.md",
        "Final mechanism paired training-seed statistics",
        comparison_rows,
    )
    cache = {
        "seed_values": all_values,
        "summaries": summary_rows,
        "comparisons": comparison_rows,
    }
    (REPORT_DIR / "kbs_final_mechanism_statistics.json").write_text(
        json.dumps(cache, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return cache


def _formatted(values: list[float]) -> str:
    return f"{np.mean(values):.3f} ({np.std(values, ddof=1):.3f})"


def _interpret(comparison: dict[str, Any], subject: str) -> str:
    mean = float(comparison["mean_paired_difference"])
    lower = float(comparison["bootstrap_ci95_lower"])
    upper = float(comparison["bootstrap_ci95_upper"])
    interval = f"{mean:.3f} [{lower:.3f}, {upper:.3f}]"
    if lower > 0:
        conclusion = (
            "nearest-neighbor selection contributes beyond sparsity alone"
            if subject == "random_k1"
            else "typed relation processing performs better under the implemented architectures"
        )
    elif upper < 0:
        conclusion = (
            "the experiment does not support a nearest-neighbor advantage"
            if subject == "random_k1"
            else "shared processing is sufficient or preferable under this protocol"
        )
    else:
        conclusion = (
            "the evidence does not separate nearest-neighbor geometry from generic low bandwidth"
            if subject == "random_k1"
            else "separate DD/AD maps are not established as necessary by five seeds"
        )
    return f"canonical minus ablation = {interval}; {conclusion}"


def _table_rows(cache: dict[str, Any]) -> list[dict[str, str]]:
    values = cache["seed_values"]
    return [
        {
            "Condition": "Canonical k=1",
            "Selection": "Nearest per type",
            "Message functions": "Typed DD/AD",
            "Common test": _formatted(values["canonical_k1"]["common"]),
            "Bank": _formatted(values["canonical_k1"]["bank"]),
            "Required comparison": "Reference",
        },
        {
            "Condition": "Random-k1",
            "Selection": "Uniform valid per type",
            "Message functions": "Typed DD/AD",
            "Common test": _formatted(values["random_k1"]["common"]),
            "Bank": _formatted(values["random_k1"]["bank"]),
            "Required comparison": "Geometry vs. sparsity",
        },
        {
            "Condition": "Untyped/shared-message k1",
            "Selection": "Nearest per type",
            "Message functions": "Shared relation map",
            "Common test": _formatted(values["untyped_k1"]["common"]),
            "Bank": _formatted(values["untyped_k1"]["bank"]),
            "Required comparison": "Typing vs. shared processing",
        },
    ]


def _write_table(rows: list[dict[str, str]]) -> str:
    stem = "kbs_final_mechanism_ablations"
    _write_csv(TABLE_DIR / f"{stem}.csv", rows)
    _write_markdown(TABLE_DIR / f"{stem}.md", "Final mechanism ablations", rows)
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Final mechanism ablations. Interception values are mean (sample SD) over five training seeds. Bank denotes frozen-checkpoint evaluation on the precommitted 400-scenario bank.}",
        r"\label{tab:missing-ablations}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llllll}",
        r"\toprule",
        r"Condition & Selection & Message functions & Common test & Bank & Required comparison \\",
        r"\midrule",
    ]
    for row in rows:
        values = [row[field] for field in rows[0]]
        values = [value.replace("_", r"\_") for value in values]
        lines.append(" & ".join(values) + r" \\")
    lines.extend((r"\bottomrule", r"\end{tabular}}", r"\end{table*}"))
    content = "\n".join(lines) + "\n"
    (TABLE_DIR / f"{stem}.tex").write_text(content, encoding="utf-8")
    return content


def _update_manuscript(cache: dict[str, Any], table: str) -> None:
    text = MANUSCRIPT.read_text(encoding="utf-8")
    start = text.index(r"\subsection{Required follow-up evidence}")
    end = text.index(r"\section{Discussion}", start)
    comparisons = {(row["comparison"], row["partition"]): row for row in cache["comparisons"]}
    random_common = comparisons[("canonical_k1_minus_random_k1", "common")]
    shared_common = comparisons[("canonical_k1_minus_untyped_k1", "common")]
    random_text = _interpret(random_common, "random_k1")
    shared_text = _interpret(shared_common, "untyped_k1")
    replacement = "\n".join(
        (
            r"\subsection{Mechanism ablations and descriptive same-scenario evidence}",
            "",
            "The two frozen five-seed ablations answer the remaining mechanism questions. "
            + random_text
            + ". For shared processing, "
            + shared_text
            + ". The shared actor contains fewer parameters than the typed actor, so the latter comparison changes both weight sharing and capacity and does not isolate semantic typing independently of model size.",
            "",
            table.rstrip(),
            "",
            r"\begin{figure*}[t]",
            r"\centering",
            r"\safegraphic{0.98\textwidth}{figs/kbs_same_scenario_relational_edges.pdf}",
            r"\caption{Descriptive same-scenario example using frozen seed-0 checkpoints and identical initial conditions. The scenario was selected before trajectory inspection by minimum summed deviation from each method's common-test mean. Defender and attacker paths, interception and penetration events, and retained DD/AD edges are shown at the fixed 25\%, 50\%, and 75\% episode fractions. This single episode illustrates policy behavior and is not causal evidence.}",
            r"\label{fig:same-scenario-edges}",
            r"\end{figure*}",
            "",
        )
    )
    updated = text[:start] + replacement + text[end:]
    old = "The random-selection and untyped-message experiments are required to turn the current optimization-bias interpretation into a more specific mechanistic claim."
    new = (
        "The completed random-selection and shared-message ablations bound the mechanism claim: "
        + random_text
        + "; "
        + shared_text
        + "."
    )
    updated = updated.replace(old, new)
    old_conclusion = "The evidence does not yet establish whether the $k=1$ advantage is specifically geometric or whether typed processing is essential; random-$k=1$ and untyped-message ablations are marked as required follow-up experiments."
    updated = updated.replace(
        old_conclusion,
        "The completed mechanism ablations further show that "
        + random_text
        + ", while "
        + shared_text
        + ".",
    )
    MANUSCRIPT.write_text(updated, encoding="utf-8")


def finalize() -> dict[str, Any]:
    """Populate Table 7 and manuscript only after every required artifact exists."""
    required = (
        FIGURE_STEM.with_suffix(".png"),
        FIGURE_STEM.with_suffix(".pdf"),
        ROOT / "reports/kbs_qualitative_scenario_selection.md",
        ROOT / "reports/kbs_same_scenario_figure_caption.md",
    )
    missing = [
        str(path.relative_to(ROOT) if path.is_relative_to(ROOT) else path)
        for path in required
        if not path.is_file()
    ]
    if missing:
        raise RuntimeError(f"refusing partial Table 7/manuscript generation; missing {missing}")
    cache = generate_statistics()
    rows = _table_rows(cache)
    table = _write_table(rows)
    _update_manuscript(cache, table)
    return {"table_rows": rows, "manuscript": str(MANUSCRIPT.relative_to(ROOT))}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("statistics", "finalize"))
    args = parser.parse_args()
    result = generate_statistics() if args.action == "statistics" else finalize()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
