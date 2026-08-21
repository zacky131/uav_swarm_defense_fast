"""Generate seed-level statistics and synchronized LaTeX tables for final completion."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from scripts.kbs.final_bank_common import METHODS, ROOT
from scripts.kbs.final_bank_common import OUTPUT_ROOT as FINAL_OUTPUT_ROOT
from scripts.kbs.final_completion_common import OUTPUT_ROOT as REACHABILITY_OUTPUT_ROOT
from uav_swarm_defense.evaluation.statistics import descriptive_statistics, paired_statistics

REPORT_ROOT = ROOT / "reports/kbs_final_completion"
TABLE_ROOT = ROOT / "paper/tables"
GENERATED_ROOT = ROOT / "paper/generated"
FINAL_METHOD_FREEZE = ROOT / "reports/kbs_final_completion/final_untouched_method_checkpoints.json"
TRAINING_SEEDS = tuple(range(5))
METRICS = {
    "interception_rate": "Interception",
    "perfect_defense": "Perfect defense",
    "penetrations": "Penetrations",
    "unique_collision_events": "Collision starts",
    "collision_contact_time_seconds": "Collision contact (s)",
    "minimum_defender_defender_separation": "Minimum separation",
    "boundary_contact_time_seconds": "Boundary contact (s)",
    "total_energy_consumed": "Energy consumed",
    "total_distance_traveled": "Distance traveled",
}


def _read(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _numeric(value: str) -> float:
    if value in {"True", "False"}:
        return float(value == "True")
    return float(value)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty artifact {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _seed_metric_means(
    rows: list[dict[str, str]], *, policy_prefix: str | None = None
) -> dict[str, list[float]]:
    if policy_prefix is not None:
        rows = [row for row in rows if row.get("policy", "").startswith(policy_prefix)]
        if not rows:
            raise RuntimeError(f"no rows matched policy prefix {policy_prefix!r}")
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        grouped[int(float(row["training_seed"]))].append(row)
    if set(grouped) != set(TRAINING_SEEDS):
        raise RuntimeError(f"expected training seeds 0--4, observed {sorted(grouped)}")
    means: dict[str, list[float]] = {}
    for metric in METRICS:
        if metric not in rows[0]:
            continue
        means[metric] = [
            float(np.mean([_numeric(row[metric]) for row in grouped[seed]]))
            for seed in TRAINING_SEEDS
        ]
    return means


def _summary_row(
    method: str, partition: str, metric: str, values: list[float], seed: int
) -> dict[str, Any]:
    stats = descriptive_statistics(values, resamples=10_000, seed=seed)
    return {
        "method": method,
        "partition": partition,
        "metric": metric,
        **{f"seed_{index}": f"{value:.9f}" for index, value in enumerate(values)},
        "mean": f"{stats['mean']:.9f}",
        "sample_sd": f"{stats['standard_deviation']:.9f}",
        "median": f"{stats['median']:.9f}",
        "iqr": f"{stats['interquartile_range']:.9f}",
        "bootstrap_ci95_lower": f"{stats['ci95_lower']:.9f}",
        "bootstrap_ci95_upper": f"{stats['ci95_upper']:.9f}",
        "inferential_replicate": "training seed",
    }


def _comparison_row(
    name: str,
    partition: str,
    metric: str,
    reference: list[float],
    comparison: list[float],
    seed: int,
) -> dict[str, Any]:
    # paired_statistics returns comparison - reference.
    stats = paired_statistics(reference, comparison, resamples=10_000, seed=seed)
    differences = np.asarray(comparison) - np.asarray(reference)
    return {
        "comparison": name,
        "partition": partition,
        "metric": metric,
        **{f"seed_{index}_difference": f"{value:.9f}" for index, value in enumerate(differences)},
        "mean_paired_difference": f"{stats['difference_mean']:.9f}",
        "sample_sd": f"{stats['difference_standard_deviation']:.9f}",
        "median": f"{stats['difference_median']:.9f}",
        "iqr": f"{stats['difference_interquartile_range']:.9f}",
        "bootstrap_ci95_lower": f"{stats['difference_ci95_lower']:.9f}",
        "bootstrap_ci95_upper": f"{stats['difference_ci95_upper']:.9f}",
        "bootstrap_resamples": 10_000,
        "ci_type": "percentile",
        "inferential_replicate": "paired training seed",
    }


def _write_markdown(path: Path, title: str, rows: list[dict[str, Any]]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    lines = [
        f"# {title}",
        "",
        "Episode outcomes are averaged within each checkpoint. Training seed is the inferential replicate.",
        "Intervals use 10,000 percentile-bootstrap resamples of the five training-seed means or paired differences.",
        "",
        "| " + " | ".join(fields) + " |",
        "|" + "|".join("---" for _ in fields) + "|",
    ]
    lines.extend(
        "| " + " | ".join(str(row.get(field, "")) for field in fields) + " |" for row in rows
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _latex_seed_table(
    path: Path, caption: str, label: str, rows: list[dict[str, Any]], *, final_bank: bool
) -> None:
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\small",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{lrrrrrrrrr}",
        r"\toprule",
        r"Method & Seed 0 & Seed 1 & Seed 2 & Seed 3 & Seed 4 & Mean & Sample SD & Median & IQR \\",
        r"\midrule",
    ]
    for row in rows:
        values = [float(row[f"seed_{seed}"]) for seed in TRAINING_SEEDS]
        lines.append(
            f"{row['method']} & "
            + " & ".join(f"{value:.3f}" for value in values)
            + f" & {float(row['mean']):.3f} & {float(row['sample_sd']):.3f}"
            + f" & {float(row['median']):.3f} & {float(row['iqr']):.3f} \\\\"
        )
    note = (
        "All checkpoints and the 500-scenario manifest were frozen before first access."
        if final_bank
        else "Checkpoint selection used validation scenarios only; neither test partition selected checkpoints."
    )
    lines.extend(
        [
            r"\bottomrule",
            r"\end{tabular}%",
            r"}",
            rf"\begin{{minipage}}{{0.98\textwidth}}\footnotesize {note} Episode outcomes are first averaged within checkpoint; training seed ($n=5$) is the inferential replicate.\end{{minipage}}",
            r"\end{table*}",
            "",
        ]
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _latex_checkpoint_table(path: Path) -> None:
    """Write the exact 25-checkpoint provenance table frozen before final-bank access."""
    payload = json.loads(FINAL_METHOD_FREEZE.read_text(encoding="utf-8"))
    records = payload["checkpoints"]
    if len(records) != 25:
        raise RuntimeError(f"expected 25 final-claim checkpoints, observed {len(records)}")
    lines = [
        r"\begin{longtable}{p{0.17\textwidth}p{0.06\textwidth}p{0.37\textwidth}p{0.25\textwidth}}",
        r"\caption{Frozen checkpoints used for the prospective final bank. Full SHA-256 digests are shown.}\label{tab:kbs-final-checkpoints}\\",
        r"\toprule",
        r"Method & Seed & Checkpoint & SHA-256 \\",
        r"\midrule",
        r"\endfirsthead",
        r"\toprule",
        r"Method & Seed & Checkpoint & SHA-256 \\",
        r"\midrule",
        r"\endhead",
    ]
    for record in records:
        label = str(record["label"]).replace("_", r"\_")
        checkpoint = str(record["path"])
        lines.append(
            f"{label} & {record['training_seed']} & \\footnotesize\\path{{{checkpoint}}} & "
            f"\\digest{{{record['sha256']}}} \\\\"
        )
    lines.extend([r"\bottomrule", r"\end{longtable}", ""])
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def generate_reachability() -> dict[str, Any]:
    """Generate common/bank Reachability-k1 summaries and nearest-minus-reachability effects."""
    partition_sources = {
        "common": (
            ROOT / "outputs/kbs_final_strengthening/topk_common/paired_episode_metrics.csv",
            REACHABILITY_OUTPUT_ROOT / "common/paired_episode_metrics.csv",
        ),
        "bank": (
            ROOT / "outputs/kbs_final_strengthening/topk_confirmatory/paired_episode_metrics.csv",
            REACHABILITY_OUTPUT_ROOT / "bank/paired_episode_metrics.csv",
        ),
    }
    cache: dict[str, Any] = {"seed_means": {}, "summaries": [], "comparisons": []}
    for partition_index, (partition, (nearest_path, reach_path)) in enumerate(
        partition_sources.items()
    ):
        nearest = _seed_metric_means(_read(nearest_path), policy_prefix="k1_seed")
        reachability = _seed_metric_means(_read(reach_path))
        cache["seed_means"][partition] = {
            "Canonical nearest k=1": nearest,
            "Reachability k=1": reachability,
        }
        for method_index, (method, values) in enumerate(
            (("Canonical nearest k=1", nearest), ("Reachability k=1", reachability))
        ):
            for metric_index, (metric, metric_values) in enumerate(values.items()):
                cache["summaries"].append(
                    _summary_row(
                        method,
                        partition,
                        metric,
                        metric_values,
                        93_000 + partition_index * 100 + method_index * 20 + metric_index,
                    )
                )
        for metric_index in range(len(set(nearest) & set(reachability))):
            metric = sorted(set(nearest) & set(reachability))[metric_index]
            cache["comparisons"].append(
                _comparison_row(
                    "Canonical nearest k=1 minus Reachability k=1",
                    partition,
                    metric,
                    reachability[metric],
                    nearest[metric],
                    94_000 + partition_index * 100 + metric_index,
                )
            )
    summary_rows = cache["summaries"]
    comparison_rows = cache["comparisons"]
    _write_csv(REPORT_ROOT / "reachability_k1_seed_metrics.csv", summary_rows)
    _write_csv(REPORT_ROOT / "reachability_k1_paired_statistics.csv", comparison_rows)
    _write_markdown(
        REPORT_ROOT / "reachability_k1_results.md",
        "Reachability-k1 results",
        summary_rows + comparison_rows,
    )
    main_rows = [
        row
        for row in summary_rows
        if row["metric"] == "interception_rate" and row["partition"] in {"common", "bank"}
    ]
    _latex_seed_table(
        TABLE_ROOT / "kbs_reachability_k1_results.tex",
        "Nearest-distance and analytical-Reachability selection at attacker bandwidth $k=1$. Values are interception rates over the existing common test and precommitted 400-scenario bank.",
        "tab:kbs-reachability-k1",
        [{**row, "method": f"{row['method']} ({row['partition']})"} for row in main_rows],
        final_bank=False,
    )
    (REPORT_ROOT / "reachability_k1_statistics.json").write_text(
        json.dumps(cache, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return cache


def generate_final_bank() -> dict[str, Any]:
    """Generate final-bank summaries and the four primary paired comparisons."""
    all_means: dict[str, dict[str, list[float]]] = {}
    summaries: list[dict[str, Any]] = []
    for method_index, method in enumerate(METHODS.values()):
        path = FINAL_OUTPUT_ROOT / method.slug / "combined/paired_episode_metrics.csv"
        means = _seed_metric_means(_read(path))
        all_means[method.slug] = means
        for metric_index, (metric, values) in enumerate(means.items()):
            summaries.append(
                _summary_row(
                    method.label,
                    "final_untouched_bank_500",
                    metric,
                    values,
                    95_000 + method_index * 20 + metric_index,
                )
            )
    comparisons: list[dict[str, Any]] = []
    nearest = all_means["nearest_k1"]
    for comparison_index, slug in enumerate(
        ("original_k2", "random_k1", "shared_k1", "reachability_k1")
    ):
        for metric_index, metric in enumerate(sorted(set(nearest) & set(all_means[slug]))):
            comparisons.append(
                _comparison_row(
                    f"Canonical nearest k=1 minus {METHODS[slug].label}",
                    "final_untouched_bank_500",
                    metric,
                    all_means[slug][metric],
                    nearest[metric],
                    96_000 + comparison_index * 100 + metric_index,
                )
            )
    _write_csv(REPORT_ROOT / "final_untouched_bank_seed_metrics.csv", summaries)
    _write_csv(REPORT_ROOT / "final_untouched_bank_paired_statistics.csv", comparisons)
    _write_markdown(
        REPORT_ROOT / "final_untouched_bank_results.md",
        "Prospective final untouched-bank results",
        summaries + comparisons,
    )
    interception_rows = [row for row in summaries if row["metric"] == "interception_rate"]
    _latex_seed_table(
        TABLE_ROOT / "kbs_final_untouched_bank.tex",
        "Prospective final untouched-bank interception. Each frozen checkpoint is evaluated once on the same 500 scenarios.",
        "tab:kbs-final-untouched-bank",
        interception_rows,
        final_bank=True,
    )
    _latex_checkpoint_table(TABLE_ROOT / "kbs_final_checkpoint_provenance.tex")
    cache = {"seed_means": all_means, "summaries": summaries, "comparisons": comparisons}
    (REPORT_ROOT / "final_untouched_bank_statistics.json").write_text(
        json.dumps(cache, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return cache


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=("reachability", "final-bank", "all"), default="all", nargs="?"
    )
    args = parser.parse_args()
    outputs: dict[str, Any] = {}
    if args.stage in {"reachability", "all"}:
        outputs["reachability"] = generate_reachability()
    if args.stage in {"final-bank", "all"}:
        outputs["final_bank"] = generate_final_bank()
    GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    (GENERATED_ROOT / "kbs_final_completion_statistics.json").write_text(
        json.dumps(outputs, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(
        json.dumps(
            {
                key: {
                    "summaries": len(value["summaries"]),
                    "comparisons": len(value["comparisons"]),
                }
                for key, value in outputs.items()
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
