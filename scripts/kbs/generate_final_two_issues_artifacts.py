"""Generate final-two-issues statistics, tables, and figures from complete outputs."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.kbs.common import OOD_CONFIGS, ROOT
from scripts.kbs.final_strengthening_common import (
    FIGURE_DIR,
    REPORT_DIR,
    five_seed_statistics,
    latex_escape,
    write_table,
)
from scripts.kbs.final_two_issues_common import OOD_LABELS, OUTPUT_ROOT, read_rows


def _number(value: Any) -> float:
    if value in (True, "True"):
        return 1.0
    if value in (False, "False"):
        return 0.0
    return float(value)


def _seed_values(
    rows: list[dict[str, str]], pattern: str, metric: str, episodes: int
) -> list[float]:
    values = []
    for seed in range(5):
        selected = [row for row in rows if row["policy"] == pattern.format(seed=seed)]
        if len(selected) != episodes:
            raise RuntimeError(
                f"expected {episodes} rows for {pattern.format(seed=seed)}, found {len(selected)}"
            )
        values.append(float(np.mean([_number(row[metric]) for row in selected])))
    return values


def _metric_values(
    rows: list[dict[str, str]], pattern: str, metric: str, episodes: int
) -> list[float]:
    return _seed_values(rows, pattern, metric, episodes)


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _save(figure: Any, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    for suffix in ("png", "pdf"):
        figure.savefig(FIGURE_DIR / f"{stem}.{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)


def _write_compact_paper_table(
    stem: str,
    rows: list[dict[str, Any]],
    caption: str,
    label: str,
) -> None:
    """Write the compact manuscript view while retaining detailed report tables."""
    fields = list(rows[0])
    latex = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{" + "l" * len(fields) + "}",
        "\\toprule",
        " & ".join(latex_escape(field.replace("_", " ")) for field in fields) + r" \\",
        "\\midrule",
    ]
    latex.extend(" & ".join(latex_escape(row[field]) for field in fields) + r" \\" for row in rows)
    latex.extend(("\\bottomrule", "\\end{tabular}}", "\\end{table*}"))
    (ROOT / "paper/tables" / f"{stem}.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")


def _comparator_ood(config: str, method: str) -> list[float]:
    if method in {"k2", "reachability"}:
        rows = read_rows(ROOT / f"outputs/stage3/ood/{config}/paired_episode_metrics.csv")
        pattern = (
            "stage3_relation_distance_final_seed{seed}__best_mission"
            if method == "k2"
            else "stage3_reachability_topk_final_seed{seed}__best_mission"
        )
    else:
        rows = read_rows(ROOT / f"outputs/kbs/ood/{config}/{method}/paired_episode_metrics.csv")
        pattern = f"stage3_{method}_inspired_final_seed{{seed}}__best_mission"
    return _seed_values(rows, pattern, "interception_rate", 100)


def k1_ood() -> None:
    """Create the complete k=1 OOD uncertainty and paired-comparison artifacts."""
    result_rows: list[dict[str, Any]] = []
    paired_rows: list[dict[str, Any]] = []
    k1_by_condition: dict[str, list[float]] = {}
    k2_by_condition: dict[str, list[float]] = {}
    for index, config in enumerate(OOD_CONFIGS):
        rows = read_rows(OUTPUT_ROOT / f"k1_ood/{config}/paired_episode_metrics.csv")
        k1 = _seed_values(rows, "k1_seed{seed}", "interception_rate", 100)
        k2 = _comparator_ood(config, "k2")
        k1_by_condition[config] = k1
        k2_by_condition[config] = k2
        stats = five_seed_statistics(k1, seed=18_000 + index)
        difference = (np.asarray(k1) - np.asarray(k2)).tolist()
        diff_stats = five_seed_statistics(difference, seed=18_100 + index)
        result_rows.append(
            {
                "condition": OOD_LABELS[config],
                **{f"seed_{seed}": f"{k1[seed]:.4f}" for seed in range(5)},
                "k1_mean": f"{stats['mean']:.4f}",
                "k1_sample_SD": f"{stats['standard_deviation']:.4f}",
                "k1_median": f"{stats['median']:.4f}",
                "k1_IQR": f"{stats['iqr']:.4f}",
                "k1_95%_CI": f"[{stats['ci95_lower']:.4f}, {stats['ci95_upper']:.4f}]",
                "k2_mean_SD": f"{np.mean(k2):.3f} +/- {np.std(k2, ddof=1):.3f}",
                "paired_k1_minus_k2": f"{diff_stats['mean']:.4f}",
                "paired_95%_CI": (
                    f"[{diff_stats['ci95_lower']:.4f}, {diff_stats['ci95_upper']:.4f}]"
                ),
            }
        )
        for method, label in (
            ("k2", "k=2"),
            ("magat", "MAGAT"),
            ("casec", "CASEC"),
            ("reachability", "Reachability Top-k"),
        ):
            other = _comparator_ood(config, method)
            differences = (np.asarray(k1) - np.asarray(other)).tolist()
            paired = five_seed_statistics(
                differences, seed=18_200 + index * 10 + len(paired_rows) % 4
            )
            paired_rows.append(
                {
                    "condition": OOD_LABELS[config],
                    "comparison": f"k=1 - {label}",
                    "paired_seed_differences": "; ".join(f"{value:.4f}" for value in differences),
                    "mean_difference": f"{paired['mean']:.4f}",
                    "95%_bootstrap_CI": (
                        f"[{paired['ci95_lower']:.4f}, {paired['ci95_upper']:.4f}]"
                    ),
                }
            )
    write_table(
        "kbs_k1_ood_results",
        result_rows,
        "Frozen k=1 versus k=2 across the eight existing OOD and population/workload conditions. Training seed is the replicate.",
        "tab:kbs-k1-ood",
    )
    _write_compact_paper_table(
        "kbs_k1_ood_results",
        [
            {
                "condition": row["condition"],
                "k1_mean_(SD)": f"{row['k1_mean']} ({row['k1_sample_SD']})",
                "k2_mean_(SD)": row["k2_mean_SD"].replace(" +/- ", " (") + ")",
                "paired_k1_minus_k2": row["paired_k1_minus_k2"],
                "paired_95%_CI": row["paired_95%_CI"],
            }
            for row in result_rows
        ],
        "Frozen k=1 versus k=2 on the exact OOD matrix. Values are mean (sample SD) "
        "over five training checkpoints; differences and intervals are paired by training seed.",
        "tab:kbs-k1-ood",
    )
    _write_csv(REPORT_DIR / "kbs_k1_ood_paired_differences.csv", paired_rows)
    markdown = [
        "# Frozen k=1 OOD results",
        "",
        "Training seed is the primary replicate. Episode rows are first averaged within checkpoint.",
        "",
        (REPORT_DIR / "kbs_k1_ood_results.md").read_text(encoding="utf-8").strip(),
        "",
        "## Paired training-seed differences",
        "",
        "| condition | comparison | paired seed differences | mean | 95% CI |",
        "|---|---|---|---:|---|",
        *(
            f"| {row['condition']} | {row['comparison']} | {row['paired_seed_differences']} | "
            f"{row['mean_difference']} | {row['95%_bootstrap_CI']} |"
            for row in paired_rows
        ),
    ]
    (REPORT_DIR / "kbs_k1_ood_results.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")

    x = np.arange(len(OOD_CONFIGS))
    figure, axis = plt.subplots(figsize=(10.8, 4.6))
    width = 0.36
    k1_means = [np.mean(k1_by_condition[config]) for config in OOD_CONFIGS]
    k2_means = [np.mean(k2_by_condition[config]) for config in OOD_CONFIGS]
    k1_sd = [np.std(k1_by_condition[config], ddof=1) for config in OOD_CONFIGS]
    k2_sd = [np.std(k2_by_condition[config], ddof=1) for config in OOD_CONFIGS]
    axis.bar(x - width / 2, k1_means, width, yerr=k1_sd, capsize=3, label="k=1")
    axis.bar(x + width / 2, k2_means, width, yerr=k2_sd, capsize=3, label="k=2")
    axis.set(
        xticks=x,
        xticklabels=[OOD_LABELS[item] for item in OOD_CONFIGS],
        ylabel="Interception rate",
        ylim=(0, 1.03),
    )
    axis.tick_params(axis="x", rotation=32, labelsize=8)
    axis.legend()
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "kbs_k1_vs_k2_ood")

    figure, axis = plt.subplots(figsize=(10.8, 4.4))
    means, lowers, uppers = [], [], []
    for index, config in enumerate(OOD_CONFIGS):
        differences = (
            np.asarray(k1_by_condition[config]) - np.asarray(k2_by_condition[config])
        ).tolist()
        stat = five_seed_statistics(differences, seed=18_500 + index)
        means.append(stat["mean"])
        lowers.append(stat["mean"] - stat["ci95_lower"])
        uppers.append(stat["ci95_upper"] - stat["mean"])
    axis.errorbar(x, means, yerr=[lowers, uppers], fmt="o", capsize=4)
    axis.axhline(0, color="black", linewidth=0.9)
    axis.set(
        xticks=x,
        xticklabels=[OOD_LABELS[item] for item in OOD_CONFIGS],
        ylabel="Paired training-seed difference (k=1 minus k=2)",
    )
    axis.tick_params(axis="x", rotation=32, labelsize=8)
    axis.grid(axis="y", alpha=0.25)
    _save(figure, "kbs_k1_ood_paired_differences")


def _reference_rows(partition: str, method: str) -> tuple[list[dict[str, str]], str, int]:
    if method in {"k1", "k2"}:
        rows = read_rows(
            ROOT
            / f"outputs/kbs_final_strengthening/topk_{'common' if partition == 'common' else 'confirmatory'}/paired_episode_metrics.csv"
        )
        return rows, f"{method}_seed{{seed}}", 100 if partition == "common" else 400
    if partition == "confirmatory":
        rows = read_rows(
            ROOT / "outputs/kbs_final_strengthening/confirmatory/paired_episode_metrics.csv"
        )
        slug = "deepsets" if method == "deepsets" else "flat_m2_matched"
        return rows, f"{slug}_seed{{seed}}", 400
    if method == "deepsets":
        return (
            read_rows(ROOT / "outputs/stage3/five_seed_completion/paired_episode_metrics.csv"),
            "stage3_deepsets_final_seed{seed}__best_mission",
            100,
        )
    return (
        read_rows(ROOT / "outputs/kbs/common_test/paired_episode_metrics.csv"),
        "kbs_flat_m2_final_seed{seed}__best_mission",
        100,
    )


def strict_local() -> None:
    """Create strict-local performance, safety, OOD, and paired artifacts."""
    strict_rows = {
        "common": read_rows(OUTPUT_ROOT / "strict_local/common/paired_episode_metrics.csv"),
        "confirmatory": read_rows(
            OUTPUT_ROOT / "strict_local/confirmatory/paired_episode_metrics.csv"
        ),
    }
    methods = (
        ("k1", "k=1 canonical actor"),
        ("strict", "k=1 strict-local actor"),
        ("k2", "k=2 canonical actor"),
        ("deepsets", "DeepSets"),
        ("flat", "Flat-M2 matched"),
    )
    summary_rows = []
    values: dict[str, dict[str, list[float]]] = {}
    for method_index, (method, label) in enumerate(methods):
        values[method] = {}
        metrics: dict[str, list[float]] = {}
        for partition in ("common", "confirmatory"):
            if method == "strict":
                rows, pattern = strict_rows[partition], "strict_local_seed{seed}"
                episodes = 100 if partition == "common" else 400
            else:
                rows, pattern, episodes = _reference_rows(partition, method)
            metrics[partition] = _seed_values(rows, pattern, "interception_rate", episodes)
            values[method][partition] = metrics[partition]
        confirm_rows, confirm_pattern, confirm_episodes = (
            (strict_rows["confirmatory"], "strict_local_seed{seed}", 400)
            if method == "strict"
            else _reference_rows("confirmatory", method)
        )
        common_stat = five_seed_statistics(metrics["common"], seed=19_000 + method_index)
        confirm_stat = five_seed_statistics(metrics["confirmatory"], seed=19_100 + method_index)
        perfect = _metric_values(confirm_rows, confirm_pattern, "perfect_defense", confirm_episodes)
        contact = _metric_values(
            confirm_rows,
            confirm_pattern,
            "collision_contact_time_seconds",
            confirm_episodes,
        )
        summary_rows.append(
            {
                "method": label,
                "common_interception_mean": f"{common_stat['mean']:.3f}",
                "common_sample_SD": f"{common_stat['standard_deviation']:.3f}",
                "confirmatory_interception_mean": f"{confirm_stat['mean']:.3f}",
                "confirmatory_sample_SD": f"{confirm_stat['standard_deviation']:.3f}",
                "confirmatory_perfect_defense": f"{np.mean(perfect):.3f}",
                "confirmatory_collision_contact_s": f"{np.mean(contact):.3f}",
            }
        )
    canonical = values["k1"]
    strict_values = values["strict"]
    effects = []
    for index, partition in enumerate(("common", "confirmatory")):
        differences = (
            np.asarray(canonical[partition]) - np.asarray(strict_values[partition])
        ).tolist()
        stat = five_seed_statistics(differences, seed=19_200 + index)
        effects.append(
            {
                "partition": partition,
                "paired_seed_differences": "; ".join(f"{value:.4f}" for value in differences),
                "canonical_minus_strict_mean": f"{stat['mean']:.4f}",
                "95%_bootstrap_CI": f"[{stat['ci95_lower']:.4f}, {stat['ci95_upper']:.4f}]",
            }
        )
    write_table(
        "kbs_strict_local_results",
        summary_rows,
        "Strict-local ablation. Common and precommitted-bank columns are explicitly separated; seed is the replicate.",
        "tab:kbs-strict-local",
    )
    _write_compact_paper_table(
        "kbs_strict_local_results",
        [
            {
                "method": row["method"],
                "common_mean_(SD)": (
                    f"{row['common_interception_mean']} ({row['common_sample_SD']})"
                ),
                "precommitted-bank_mean_(SD)": (
                    f"{row['confirmatory_interception_mean']} ({row['confirmatory_sample_SD']})"
                ),
                "perfect_defense": row["confirmatory_perfect_defense"],
                "collision_contact_(s)": row["confirmatory_collision_contact_s"],
            }
            for row in summary_rows
        ],
        "Strict-local ablation. Interception values are mean (sample SD) over five "
        "training checkpoints; safety columns use the precommitted 400-scenario bank.",
        "tab:kbs-strict-local",
    )
    _write_csv(REPORT_DIR / "kbs_strict_local_paired_effect.csv", effects)
    with (REPORT_DIR / "kbs_strict_local_results.md").open("a", encoding="utf-8") as stream:
        stream.write("\n## Paired canonical k=1 minus strict-local effects\n\n")
        stream.write("| partition | paired seed differences | mean | 95% CI |\n")
        stream.write("|---|---|---:|---|\n")
        for row in effects:
            stream.write(
                f"| {row['partition']} | {row['paired_seed_differences']} | "
                f"{row['canonical_minus_strict_mean']} | {row['95%_bootstrap_CI']} |\n"
            )

    safety_rows = []
    safety_metrics = (
        "interception_rate",
        "penetrations",
        "perfect_defense",
        "unique_collision_events",
        "collision_pair_steps",
        "collision_contact_time_seconds",
        "episodes_with_collision",
        "minimum_defender_defender_separation",
        "boundary_entry_events",
        "boundary_contact_time_seconds",
        "total_energy_consumed",
        "total_distance_traveled",
    )
    for partition, episodes in (("common", 100), ("confirmatory", 400)):
        canonical_rows, canonical_pattern, _ = _reference_rows(partition, "k1")
        for method, rows, pattern in (
            ("k=1 canonical", canonical_rows, canonical_pattern),
            ("k=1 strict-local", strict_rows[partition], "strict_local_seed{seed}"),
        ):
            for seed in range(5):
                selected = [row for row in rows if row["policy"] == pattern.format(seed=seed)]
                if len(selected) != episodes:
                    raise RuntimeError(
                        f"incomplete safety rows for {method} {partition} seed {seed}"
                    )
                scheduled = [_number(row["total_attackers_spawned"]) for row in selected]
                penetration_rate = float(
                    np.mean(
                        [
                            _number(row["penetrations"]) / max(total, 1.0)
                            for row, total in zip(selected, scheduled, strict=True)
                        ]
                    )
                )
                item: dict[str, Any] = {
                    "partition": partition,
                    "method": method,
                    "training_seed": seed,
                    "penetration_rate": f"{penetration_rate:.5f}",
                }
                for metric in safety_metrics:
                    item[metric] = f"{np.mean([_number(row[metric]) for row in selected]):.5f}"
                safety_rows.append(item)
    _write_csv(REPORT_DIR / "kbs_strict_local_safety.csv", safety_rows)

    x = np.arange(2)
    figure, axis = plt.subplots(figsize=(7.2, 4.4))
    width = 0.34
    for offset, method, label in (
        (-width / 2, "k1", "canonical k=1"),
        (width / 2, "strict", "strict-local k=1"),
    ):
        means = [np.mean(values[method][part]) for part in ("common", "confirmatory")]
        deviations = [np.std(values[method][part], ddof=1) for part in ("common", "confirmatory")]
        axis.bar(x + offset, means, width, yerr=deviations, capsize=4, label=label)
    axis.set(
        xticks=x,
        xticklabels=("Common test", "Precommitted bank"),
        ylabel="Interception rate",
        ylim=(0, 1.03),
    )
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    _save(figure, "kbs_strict_local_comparison")

    figure, axis = plt.subplots(figsize=(7.2, 4.8))
    for method, label, color in (
        ("k=1 canonical", "canonical k=1", "#4C78A8"),
        ("k=1 strict-local", "strict-local k=1", "#E45756"),
    ):
        selected = [
            row
            for row in safety_rows
            if row["partition"] == "confirmatory" and row["method"] == method
        ]
        axis.scatter(
            [float(row["collision_contact_time_seconds"]) for row in selected],
            [float(row["interception_rate"]) for row in selected],
            label=label,
            color=color,
            s=48,
        )
    axis.set(xlabel="Collision-contact seconds per episode", ylabel="Interception rate")
    axis.grid(alpha=0.25)
    axis.legend()
    _save(figure, "kbs_strict_local_mission_safety")

    strict_ood_rows = []
    for index, config in enumerate(OOD_CONFIGS):
        rows = read_rows(OUTPUT_ROOT / f"strict_local/{config}/paired_episode_metrics.csv")
        strict_ood = _seed_values(rows, "strict_local_seed{seed}", "interception_rate", 100)
        k2 = _comparator_ood(config, "k2")
        differences = (np.asarray(strict_ood) - np.asarray(k2)).tolist()
        strict_stat = five_seed_statistics(strict_ood, seed=19_500 + index)
        diff_stat = five_seed_statistics(differences, seed=19_600 + index)
        strict_ood_rows.append(
            {
                "condition": OOD_LABELS[config],
                "strict_local_seed_means": "; ".join(f"{value:.4f}" for value in strict_ood),
                "strict_local_mean_SD": f"{strict_stat['mean']:.3f} +/- {strict_stat['standard_deviation']:.3f}",
                "strict_local_minus_k2": f"{diff_stat['mean']:.4f}",
                "95%_bootstrap_CI": f"[{diff_stat['ci95_lower']:.4f}, {diff_stat['ci95_upper']:.4f}]",
            }
        )
    _write_csv(REPORT_DIR / "kbs_strict_local_ood_results.csv", strict_ood_rows)


def _write_manuscript_fragments() -> None:
    """Write result-dependent LaTeX only after both matrices are complete."""
    generated = ROOT / "paper/generated"
    generated.mkdir(parents=True, exist_ok=True)
    k1_means, k2_means, strict_ood_means = [], [], []
    for config in OOD_CONFIGS:
        k1_rows = read_rows(OUTPUT_ROOT / f"k1_ood/{config}/paired_episode_metrics.csv")
        strict_rows = read_rows(OUTPUT_ROOT / f"strict_local/{config}/paired_episode_metrics.csv")
        k1_means.append(np.mean(_seed_values(k1_rows, "k1_seed{seed}", "interception_rate", 100)))
        k2_means.append(np.mean(_comparator_ood(config, "k2")))
        strict_ood_means.append(
            np.mean(
                _seed_values(
                    strict_rows,
                    "strict_local_seed{seed}",
                    "interception_rate",
                    100,
                )
            )
        )
    better_count = sum(left > right for left, right in zip(k1_means, k2_means, strict=True))
    better_text = "all eight" if better_count == 8 else f"{better_count} of eight"
    strict_better_count = sum(
        left > right for left, right in zip(strict_ood_means, k2_means, strict=True)
    )
    strict_better_text = (
        "all eight" if strict_better_count == 8 else f"{strict_better_count} of eight"
    )
    generalization = (
        "The frozen $k=1$ actor has now been evaluated on the same eight-condition OOD matrix as "
        f"$k=2$. It exceeds the $k=2$ mean in {better_text} conditions. "
        "Exact five-seed estimates, sample SDs, and paired training-seed intervals are reported in "
        "\\cref{tab:kbs-k1-ood}. These are population/workload and environment stress tests, not an "
        "unrestricted scalability claim.\n\n"
        "\\input{tables/kbs_k1_ood_results.tex}\n\n"
        "\\FigureOrPlaceholder{figures/kbs_k1_vs_k2_ood.pdf}{0.94}{k=1 and k=2 OOD comparison.}"
        "{Frozen $k=1$ versus original $k=2$ across the exact eight-condition OOD matrix. Bars are "
        "five-checkpoint means and error bars are sample SDs.}{fig:kbs-k1-k2-ood}\n\n"
        "\\FigureOrPlaceholder{figures/kbs_k1_ood_paired_differences.pdf}{0.94}{Paired k=1 minus "
        "k=2 OOD differences.}{Paired training-seed OOD differences for $k=1$ minus $k=2$. "
        "Positive values favor the tighter bottleneck; bars are 95\\% bootstrap intervals over five "
        "paired training seeds.}{fig:kbs-k1-ood-paired}\n"
    )
    (generated / "kbs_final_two_issues_generalization.tex").write_text(
        generalization, encoding="utf-8"
    )

    common_strict = read_rows(OUTPUT_ROOT / "strict_local/common/paired_episode_metrics.csv")
    confirm_strict = read_rows(OUTPUT_ROOT / "strict_local/confirmatory/paired_episode_metrics.csv")
    common_canonical, common_pattern, _ = _reference_rows("common", "k1")
    confirm_canonical, confirm_pattern, _ = _reference_rows("confirmatory", "k1")
    strict_common_values = _seed_values(
        common_strict, "strict_local_seed{seed}", "interception_rate", 100
    )
    strict_confirm_values = _seed_values(
        confirm_strict, "strict_local_seed{seed}", "interception_rate", 400
    )
    canonical_common_values = _seed_values(
        common_canonical, common_pattern, "interception_rate", 100
    )
    canonical_confirm_values = _seed_values(
        confirm_canonical, confirm_pattern, "interception_rate", 400
    )
    common_difference = np.mean(canonical_common_values) - np.mean(strict_common_values)
    confirm_difference = np.mean(canonical_confirm_values) - np.mean(strict_confirm_values)
    confirm_effect = five_seed_statistics(
        (np.asarray(canonical_confirm_values) - np.asarray(strict_confirm_values)).tolist(),
        seed=19_201,
    )
    canonical_perfect = np.mean(
        _metric_values(confirm_canonical, confirm_pattern, "perfect_defense", 400)
    )
    strict_perfect = np.mean(
        _metric_values(confirm_strict, "strict_local_seed{seed}", "perfect_defense", 400)
    )
    canonical_contact = np.mean(
        _metric_values(
            confirm_canonical,
            confirm_pattern,
            "collision_contact_time_seconds",
            400,
        )
    )
    strict_contact = np.mean(
        _metric_values(
            confirm_strict,
            "strict_local_seed{seed}",
            "collision_contact_time_seconds",
            400,
        )
    )
    execution = (
        "The five-seed strict-local $k=1$ ablation preserves the actor architecture and centralized "
        "training critic while removing the mission-service fields listed above. Its mean interception "
        f"is {np.mean(strict_common_values):.3f} on the common test and "
        f"{np.mean(strict_confirm_values):.3f} on the precommitted 400-scenario bank, compared with "
        f"{np.mean(canonical_common_values):.3f} and {np.mean(canonical_confirm_values):.3f} for the "
        "canonical $k=1$ actor. The canonical-minus-strict gaps are therefore "
        f"{common_difference:.3f} and {confirm_difference:.3f}; the latter has a paired "
        f"95\\% bootstrap interval [{confirm_effect['ci95_lower']:.4f}, "
        f"{confirm_effect['ci95_upper']:.4f}] over training seeds. On the 400-scenario bank, "
        f"perfect defense changes from {canonical_perfect:.3f} to {strict_perfect:.3f} and "
        f"collision contact from {canonical_contact:.3f} to {strict_contact:.3f}~s per episode. "
        "Thus the mission-rate loss is small, but the strict-local actor is not safer on the "
        "reported collision-contact measure.\n\n"
        "\\input{tables/kbs_strict_local_results.tex}\n\n"
        "\\FigureOrPlaceholder{figures/kbs_strict_local_comparison.pdf}{0.78}{Canonical and "
        "strict-local comparison.}{Canonical versus strict-local $k=1$ interception on the common "
        "and precommitted-bank protocols. Error bars are sample SDs over training seeds.}"
        "{fig:kbs-strict-local}\n\n"
        "\\FigureOrPlaceholder{figures/kbs_strict_local_mission_safety.pdf}{0.72}{Strict-local "
        "mission--safety comparison.}{Confirmatory interception and collision-contact duration for "
        "canonical and strict-local $k=1$ checkpoints.}{fig:kbs-strict-local-safety}\n"
    )
    (generated / "kbs_final_two_issues_execution.tex").write_text(execution, encoding="utf-8")
    discussion = (
        "\\subsection{Relational bottleneck versus mission-level information}\n\n"
        "The strict-local comparison isolates actor information rather than learning machinery: the "
        "relation budget, message functions, critic, reward, curriculum, PPO hyperparameters, and "
        "validation rule are unchanged. "
        f"Removing assignment, communication-only, group-label, and global-progress inputs changes "
        f"confirmatory interception by {-confirm_difference:+.3f} relative to the canonical actor. "
        f"Across the OOD matrix the strict-local mean exceeds the original $k=2$ mean in "
        f"{strict_better_text} "
        "conditions. These measurements quantify the dependence on mission-service information; "
        "they do not convert simulation evidence into a communication-free deployment claim.\n"
    )
    (generated / "kbs_final_two_issues_discussion.tex").write_text(discussion, encoding="utf-8")
    limitations = (
        "\\item The canonical actor uses mission-level and simulator-maintained fields and should be "
        "described as decentralized execution with mission-service support. The completed strict-local "
        f"ablation obtains {np.mean(strict_confirm_values):.3f} confirmatory interception versus "
        f"{np.mean(canonical_confirm_values):.3f} for canonical $k=1$; it remains a simulation result.\n"
        "\\item The strongest $k=1$ follow-up has now been evaluated on the eight enumerated OOD "
        f"conditions and exceeds $k=2$ in {better_text} condition means. This finite bundled matrix "
        "does not establish unrestricted scalability or isolate every shifted factor.\n"
    )
    (generated / "kbs_final_two_issues_limitations.tex").write_text(limitations, encoding="utf-8")
    conclusion = (
        f"The frozen $k=1$ actor exceeds the original $k=2$ mean in {better_text} OOD "
        "conditions. The strict-local ablation obtains "
        f"{np.mean(strict_common_values):.3f}/{np.mean(strict_confirm_values):.3f} on the "
        "common/precommitted-bank protocols. These results bound both relational-coverage robustness "
        "and dependence on mission-service information without changing any previously frozen result."
    )
    (generated / "kbs_final_two_issues_conclusion.tex").write_text(
        conclusion + "\n", encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("section", choices=("k1-ood", "strict-local", "all"))
    args = parser.parse_args()
    if args.section in {"k1-ood", "all"}:
        k1_ood()
    if args.section in {"strict-local", "all"}:
        strict_local()
    if args.section == "all":
        _write_manuscript_fragments()
    print(json.dumps({"status": "complete", "section": args.section}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
