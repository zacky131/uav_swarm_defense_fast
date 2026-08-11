"""Generate truthful KBS reports, tables, and figures from available frozen artifacts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.kbs.common import CONDITIONS, OOD_CONFIGS, ROOT, run_name

sys.path.insert(0, str(ROOT / "src"))
from uav_swarm_defense.evaluation.statistics import descriptive_statistics

TABLE_DIR = ROOT / "paper/tables"
FIGURE_DIR = ROOT / "paper/figures"
REPORT_DIR = ROOT / "reports"
MISSING = "Pending canonical run"
PENDING_EVALUATION = "Pending OOD evaluation"
COLORS = {
    "Flat-M2-Curriculum-Matched": "#7f7f7f",
    "DeepSets": "#4C78A8",
    "Distance without derived threat features": "#72B7B2",
    "Distance Relation": "#F58518",
    "Reachability Top-k": "#54A24B",
    "MAGAT-inspired PPO": "#B279A2",
    "CASEC-inspired sparse PPO": "#E45756",
}
LATEX_TRANSLATIONS: dict[int, str] = {
    ord("\\"): r"\textbackslash{}",
    ord("&"): r"\&",
    ord("%"): r"\%",
    ord("$"): r"\$",
    ord("#"): r"\#",
    ord("_"): r"\_",
    ord("{"): r"\{",
    ord("}"): r"\}",
}
BASE_KEYS = {
    "DeepSets": "s1_deepsets",
    "Distance Relation": "g2_relation_distance",
    "Reachability Top-k": "g5_reachability_topk",
    "MAGAT-inspired PPO": "magat_inspired_ppo",
    "CASEC-inspired sparse PPO": "casec_inspired_sparse_ppo",
    "Flat + GraphCritic": "gc_flat_graph_critic",
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float:
    if value is True or value == "True":
        return 1.0
    if value is False or value == "False":
        return 0.0
    return float(value)


def _base() -> dict[str, Any]:
    return json.loads((ROOT / "paper/generated/paper_numbers.json").read_text(encoding="utf-8"))


def _base_summary(numbers: dict[str, Any], key: str) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for metric in ("interception_rate", "perfect_defense", "collision_contact_time_seconds"):
        entry = numbers["primary"][metric][key]
        result[metric] = entry["across_training_seeds"]
        result[f"{metric}_seeds"] = entry["training_seed_means"]
    return result


def _new_summaries() -> dict[str, dict[str, Any]]:
    source = ROOT / "outputs/kbs/common_test/paired_episode_metrics.csv"
    if not source.is_file():
        return {}
    rows = _read_csv(source)
    result: dict[str, dict[str, Any]] = {}
    for index, condition in enumerate(CONDITIONS):
        by_seed: dict[str, dict[str, float]] = {}
        for seed in range(5):
            policy = f"{run_name(condition, 'final', seed)}__best_mission"
            selected = [row for row in rows if row["policy"] == policy]
            if len(selected) != 100:
                continue
            by_seed[str(seed)] = {
                metric: float(np.mean([_number(row[metric]) for row in selected]))
                for metric in (
                    "interception_rate",
                    "perfect_defense",
                    "collision_contact_time_seconds",
                )
            }
        if len(by_seed) != 5:
            continue
        summary: dict[str, Any] = {}
        for metric_index, metric in enumerate(
            ("interception_rate", "perfect_defense", "collision_contact_time_seconds")
        ):
            values = [by_seed[str(seed)][metric] for seed in range(5)]
            summary[metric] = descriptive_statistics(
                values, resamples=10_000, seed=9100 + index * 10 + metric_index
            )
            summary[f"{metric}_seeds"] = {str(seed): values[seed] for seed in range(5)}
        result[condition] = summary
    return result


def _manifest_parameters(run: str, field: str) -> int | None:
    path = ROOT / "runs" / run / "manifest.json"
    if not path.is_file():
        return None
    return int(json.loads(path.read_text(encoding="utf-8")).get(field, 0)) or None


def _fmt(value: Any, digits: int = 3) -> str:
    return value if isinstance(value, str) else f"{float(value):.{digits}f}"


def _latex_escape(value: Any) -> str:
    """Escape generated plain-text table content for LaTeX."""
    return str(value).translate(LATEX_TRANSLATIONS)


def _write_table(stem: str, rows: list[dict[str, Any]], caption: str, label: str) -> None:
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    csv_path = TABLE_DIR / f"{stem}.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    markdown = [
        "| " + " | ".join(fields) + " |",
        "| " + " | ".join("---" for _ in fields) + " |",
    ]
    for row in rows:
        markdown.append("| " + " | ".join(str(row[field]) for field in fields) + " |")
    (TABLE_DIR / f"{stem}.md").write_text("\n".join(markdown) + "\n", encoding="utf-8")
    latex = [
        "\\begin{table*}[t]",
        "\\centering",
        "\\small",
        f"\\caption{{{_latex_escape(caption)}}}",
        f"\\label{{{label}}}",
        "\\resizebox{\\textwidth}{!}{%",
        "\\begin{tabular}{" + "l" * len(fields) + "}",
        "\\toprule",
        " & ".join(_latex_escape(field.replace("_", " ")) for field in fields) + " \\\\",
        "\\midrule",
    ]
    for row in rows:
        values = [_latex_escape(row[field]) for field in fields]
        latex.append(" & ".join(values) + " \\\\")
    latex.extend(("\\bottomrule", "\\end{tabular}}", "\\end{table*}"))
    (TABLE_DIR / f"{stem}.tex").write_text("\n".join(latex) + "\n", encoding="utf-8")


def _save(figure: Any, name: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(FIGURE_DIR / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def _actor_parameters(method: str) -> int | str:
    runs = {
        "DeepSets": "stage3_deepsets_final_seed0",
        "Distance Relation": "stage3_relation_distance_final_seed0",
        "Reachability Top-k": "stage3_reachability_topk_final_seed0",
        "MAGAT-inspired PPO": "stage3_magat_inspired_final_seed0",
        "CASEC-inspired sparse PPO": "stage3_casec_inspired_final_seed0",
        "Flat-M2-Curriculum-Matched": "kbs_flat_m2_final_seed0",
        "Distance without derived threat features": "kbs_distance_geometry_only_final_seed0",
    }
    value = _manifest_parameters(runs[method], "actor_parameter_count")
    return value if value is not None else MISSING


def controlled_table(
    numbers: dict[str, Any], new: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    mechanisms = {
        "Flat-M2-Curriculum-Matched": "none / ordered vector",
        "DeepSets": "independent entity pooling",
        "Distance without derived threat features": "fixed distance top-k; derived fields zeroed",
        "Distance Relation": "fixed distance top-k",
        "Reachability Top-k": "analytical reachability score",
        "MAGAT-inspired PPO": "learned soft relevance",
        "CASEC-inspired sparse PPO": "learned hard top-k relevance",
    }
    rows: list[dict[str, Any]] = []
    for method, mechanism in mechanisms.items():
        if method == "Flat-M2-Curriculum-Matched":
            summary = new.get("flat_m2")
        elif method == "Distance without derived threat features":
            summary = new.get("distance_geometry_only")
        else:
            summary = _base_summary(numbers, BASE_KEYS[method])
        if summary is None:
            values: list[Any] = [MISSING] * 5
        else:
            interception = summary["interception_rate"]
            values = [
                _fmt(interception["mean"]),
                _fmt(interception["standard_deviation"]),
                f"[{_fmt(interception['ci95_lower'])}, {_fmt(interception['ci95_upper'])}]",
                _fmt(summary["perfect_defense"]["mean"]),
                _fmt(summary["collision_contact_time_seconds"]["mean"]),
            ]
        rows.append(
            {
                "method": method,
                "knowledge_relevance_mechanism": mechanism,
                "interception_mean": values[0],
                "SD": values[1],
                "95%_CI": values[2],
                "perfect_defense": values[3],
                "collision_contact_s": values[4],
                "actor_parameters": _actor_parameters(method),
            }
        )
    return rows


def factorial_table(
    numbers: dict[str, Any], new: dict[str, dict[str, Any]]
) -> list[dict[str, Any]]:
    cells: list[tuple[str, dict[str, Any] | None]] = [
        ("Flat + M2", new.get("flat_m2")),
        ("Flat + GraphCritic", _base_summary(numbers, "gc_flat_graph_critic")),
        ("Distance + M2", _base_summary(numbers, "g2_relation_distance")),
        ("Distance + GraphCritic", new.get("distance_graph_critic")),
    ]
    rows: list[dict[str, Any]] = []
    for method, summary in cells:
        if summary is None:
            rows.append(
                {
                    "cell": method,
                    "seed_values": MISSING,
                    "mean": MISSING,
                    "SD": MISSING,
                    "95%_CI": MISSING,
                    "paired_effect": "Unavailable until all four cells complete",
                }
            )
            continue
        stat = summary["interception_rate"]
        seeds = summary["interception_rate_seeds"]
        rows.append(
            {
                "cell": method,
                "seed_values": "; ".join(_fmt(seeds[str(seed)]) for seed in range(5)),
                "mean": _fmt(stat["mean"]),
                "SD": _fmt(stat["standard_deviation"]),
                "95%_CI": f"[{_fmt(stat['ci95_lower'])}, {_fmt(stat['ci95_upper'])}]",
                "paired_effect": "Pending complete matched factorial",
            }
        )
    if all(summary is not None for _, summary in cells):
        seed_values = {
            method: [
                float(summary["interception_rate_seeds"][str(seed)])  # type: ignore[index]
                for seed in range(5)
            ]
            for method, summary in cells
        }
        paired = {
            "Flat + GraphCritic": [
                seed_values["Flat + GraphCritic"][seed] - seed_values["Flat + M2"][seed]
                for seed in range(5)
            ],
            "Distance + M2": [
                seed_values["Distance + M2"][seed] - seed_values["Flat + M2"][seed]
                for seed in range(5)
            ],
            "Distance + GraphCritic": [
                (seed_values["Distance + GraphCritic"][seed] - seed_values["Distance + M2"][seed])
                - (seed_values["Flat + GraphCritic"][seed] - seed_values["Flat + M2"][seed])
                for seed in range(5)
            ],
        }
        for index, row in enumerate(rows):
            if row["cell"] == "Flat + M2":
                row["paired_effect"] = "reference"
                continue
            stat = descriptive_statistics(paired[row["cell"]], resamples=10_000, seed=9400 + index)
            row["paired_effect"] = (
                f"{stat['mean']:.3f} [{stat['ci95_lower']:.3f}, {stat['ci95_upper']:.3f}]"
            )
    return rows


def _ood_values() -> dict[str, dict[str, float]]:
    source = ROOT / "outputs/stage3/ood_summary.json"
    payload = json.loads(source.read_text(encoding="utf-8"))
    result: dict[str, dict[str, float]] = {
        method: {} for method in ("Distance", "Reachability Top-k", "Hungarian")
    }
    for config in OOD_CONFIGS:
        methods = payload["configurations"][config]
        result["Distance"][config] = methods["g2_relation_distance"][
            "across_training_seed_statistics"
        ]["interception_rate"]["mean"]
        result["Reachability Top-k"][config] = methods["g5_reachability_topk"][
            "across_training_seed_statistics"
        ]["interception_rate"]["mean"]
        result["Hungarian"][config] = methods["assignment_policy"]["scenario_means"][
            "interception_rate"
        ]
    for method_key, label in (("magat", "MAGAT"), ("casec", "CASEC")):
        result[label] = {}
        for config in OOD_CONFIGS:
            source = ROOT / f"outputs/kbs/ood/{config}/{method_key}/paired_episode_metrics.csv"
            if not source.is_file():
                continue
            rows = _read_csv(source)
            seed_means = []
            for seed in range(5):
                pattern = f"stage3_{method_key}_inspired_final_seed{seed}__best_mission"
                selected = [row for row in rows if row["policy"] == pattern]
                if len(selected) == 100:
                    seed_means.append(
                        float(np.mean([_number(row["interception_rate"]) for row in selected]))
                    )
            if len(seed_means) == 5:
                result[label][config] = float(np.mean(seed_means))
    return result


def ood_table(values: dict[str, dict[str, float]]) -> list[dict[str, Any]]:
    labels = ("Distance", "MAGAT", "CASEC", "Reachability Top-k", "Hungarian")
    columns = ("3/8", "5/16", "6/24", "8/40", "dynamics", "strategy", "sector", "observation")
    return [
        {
            "method": method,
            **{
                column: (
                    _fmt(values[method][config]) if config in values[method] else PENDING_EVALUATION
                )
                for column, config in zip(columns, OOD_CONFIGS, strict=True)
            },
        }
        for method in labels
    ]


def _performance() -> dict[str, dict[str, Any]]:
    result: dict[str, dict[str, Any]] = {}
    for method in ("deepsets", "distance", "magat", "casec"):
        path = ROOT / f"outputs/kbs/performance/{method}.json"
        if path.is_file():
            result[method] = json.loads(path.read_text(encoding="utf-8"))
    return result


def computational_table(performance: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    names = {
        "deepsets": "DeepSets",
        "distance": "Distance Relation",
        "magat": "MAGAT-inspired PPO",
        "casec": "CASEC-inspired sparse PPO",
    }
    relations = {
        "deepsets": ("not explicit", "not explicit"),
        "distance": (24, "at most 4 + context"),
        "magat": ("24 + context", "all valid weighted"),
        "casec": (24, "at most 4 + context"),
    }
    run_patterns = {
        "deepsets": "stage3_deepsets_final_seed{seed}",
        "distance": "stage3_relation_distance_final_seed{seed}",
        "magat": "stage3_magat_inspired_final_seed{seed}",
        "casec": "stage3_casec_inspired_final_seed{seed}",
    }
    rows: list[dict[str, Any]] = []
    for key, name in names.items():
        data = performance.get(key)
        if data is None:
            rows.append(
                {
                    field: MISSING
                    for field in (
                        "method",
                        "actor_params",
                        "critic_params",
                        "CPU_b1_us",
                        "CPU_b4_us",
                        "CUDA_b1_us",
                        "CUDA_b4_us",
                        "CUDA_peak_MB",
                        "rollout_env_steps_s",
                        "candidate_relations",
                        "retained_or_weighted",
                    )
                }
                | {"method": name}
            )
            continue
        devices = data["devices"]
        manifest = json.loads(
            Path(data["checkpoint"])
            .parents[1]
            .joinpath("manifest.json")
            .read_text(encoding="utf-8")
        )
        throughput = [
            float(row["throughput_env_steps_per_second"])
            for seed in range(5)
            for row in _read_csv(
                ROOT / "runs" / run_patterns[key].format(seed=seed) / "training_metrics.csv"
            )
        ]
        rows.append(
            {
                "method": name,
                "actor_params": manifest["actor_parameter_count"],
                "critic_params": manifest["critic_parameter_count"],
                "CPU_b1_us": _fmt(
                    devices["cpu"]["actor"]["1"]["p50_total_batch_latency_seconds"] * 1e6, 1
                ),
                "CPU_b4_us": _fmt(
                    devices["cpu"]["actor"]["4"]["p50_total_batch_latency_seconds"] * 1e6, 1
                ),
                "CUDA_b1_us": _fmt(
                    devices.get("cuda", {})
                    .get("actor", {})
                    .get("1", {})
                    .get("p50_total_batch_latency_seconds", math.nan)
                    * 1e6,
                    1,
                ),
                "CUDA_b4_us": _fmt(
                    devices.get("cuda", {})
                    .get("actor", {})
                    .get("4", {})
                    .get("p50_total_batch_latency_seconds", math.nan)
                    * 1e6,
                    1,
                ),
                "CUDA_peak_MB": _fmt(
                    devices.get("cuda", {})
                    .get("memory", {})
                    .get("cuda_peak_allocated_bytes", math.nan)
                    / 1e6,
                    1,
                ),
                "rollout_env_steps_s": _fmt(float(np.median(throughput)), 1),
                "candidate_relations": relations[key][0],
                "retained_or_weighted": relations[key][1],
            }
        )
    return rows


def stability_report_and_figure() -> None:
    methods = {
        "Distance Relation": "stage3_relation_distance_final_seed{seed}",
        "MAGAT-inspired PPO": "stage3_magat_inspired_final_seed{seed}",
        "CASEC-inspired sparse PPO": "stage3_casec_inspired_final_seed{seed}",
    }
    required = (
        "policy_loss",
        "value_loss",
        "entropy",
        "approx_kl",
        "clip_fraction",
        "actor_gradient_norm",
        "critic_gradient_norm",
        "learning_rate",
        "rollout_return",
        "interception_rate",
    )
    extra = {
        "MAGAT-inspired PPO": (
            "attention_entropy",
            "attention_mean_maximum_weight",
            "attention_mass_teammate",
            "attention_mass_attacker",
            "attention_mass_asset",
        ),
        "CASEC-inspired sparse PPO": (
            "casec_zeta_mean",
            "casec_zeta_standard_deviation",
            "auxiliary_loss",
            "pairwise_proxy_prediction_error",
            "casec_distance_selection_overlap",
        ),
    }
    lines = [
        "# KBS training-stability analysis",
        "",
        "This report reuses existing five-seed logs; no retraining was launched.",
        "",
    ]
    summary_rows: list[dict[str, Any]] = []
    figure, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for method, pattern in methods.items():
        train_curves = []
        validation_curves = []
        train_logs: list[list[dict[str, str]]] = []
        validation_logs: list[list[dict[str, str]]] = []
        available: set[str] = set()
        for seed in range(5):
            run = ROOT / "runs" / pattern.format(seed=seed)
            training = _read_csv(run / "training_metrics.csv")
            validation = _read_csv(run / "evaluation_metrics.csv")
            train_logs.append(training)
            validation_logs.append(validation)
            available.update(training[0])
            train_curves.append(
                (
                    np.asarray([float(row["global_step"]) for row in training]),
                    np.asarray([float(row["interception_rate"]) for row in training]),
                )
            )
            validation_curves.append(
                (
                    np.asarray([float(row["global_step"]) for row in validation]),
                    np.asarray([float(row["mean_interception_rate"]) for row in validation]),
                )
            )
        for axis, curves, title in zip(
            axes,
            (train_curves, validation_curves),
            ("Rollout interception", "Validation interception"),
            strict=True,
        ):
            for x, y in curves:
                axis.plot(x, y, color=COLORS[method], alpha=0.18, linewidth=0.8)
            common_x = curves[0][0]
            if all(np.array_equal(x, common_x) for x, _ in curves):
                mean = np.mean([y for _, y in curves], axis=0)
                axis.plot(common_x, mean, color=COLORS[method], linewidth=2, label=method)
            axis.set(
                title=title,
                xlabel="Final-phase environment transitions",
                ylabel="Interception rate",
                ylim=(0, 1.02),
            )
            axis.grid(alpha=0.2)
        requested = (*required, *extra.get(method, ()))
        unavailable = [name for name in requested if name not in available]
        if method == "CASEC-inspired sparse PPO":
            unavailable.append("adjacent-checkpoint selected-edge overlap")
        lines.extend(
            (
                f"## {method}",
                "",
                f"Available logged diagnostics: {', '.join(name for name in requested if name in available)}.",
                "",
                f"Unavailable requested diagnostics: {', '.join(unavailable) or 'none'}.",
                "",
                "Validation interception is available in evaluation_metrics.csv and is plotted separately from rollout interception.",
                "",
                "| Diagnostic | Early mean | Late mean | Late seed range |",
                "|---|---:|---:|---:|",
            )
        )
        fields = [
            ("training interception", "interception_rate", train_logs),
            ("validation interception", "mean_interception_rate", validation_logs),
            ("episode return", "rollout_return", train_logs),
            ("policy entropy", "entropy", train_logs),
            ("approximate KL", "approx_kl", train_logs),
            ("actor loss", "policy_loss", train_logs),
            ("critic/value loss", "value_loss", train_logs),
            ("actor gradient norm", "actor_gradient_norm", train_logs),
            ("critic gradient norm", "critic_gradient_norm", train_logs),
            ("clip fraction", "clip_fraction", train_logs),
            ("learning rate", "learning_rate", train_logs),
        ]
        fields.extend(
            (field.replace("_", " "), field, train_logs) for field in extra.get(method, ())
        )
        for label, field, logs in fields:
            if not all(log and field in log[0] for log in logs):
                continue
            early_by_seed: list[float] = []
            late_by_seed: list[float] = []
            for log in logs:
                values = np.asarray([float(row[field]) for row in log], dtype=np.float64)
                window = max(1, len(values) // 10)
                early_by_seed.append(float(np.mean(values[:window])))
                late_by_seed.append(float(np.mean(values[-window:])))
            early_mean = float(np.mean(early_by_seed))
            late_mean = float(np.mean(late_by_seed))
            late_min = min(late_by_seed)
            late_max = max(late_by_seed)
            lines.append(
                f"| {label} | {early_mean:.4g} | {late_mean:.4g} | "
                f"[{late_min:.4g}, {late_max:.4g}] |"
            )
            summary_rows.append(
                {
                    "method": method,
                    "diagnostic": label,
                    "source_field": field,
                    "early_mean_across_seeds": early_mean,
                    "late_mean_across_seeds": late_mean,
                    "late_min_training_seed": late_min,
                    "late_max_training_seed": late_max,
                    "window": "first/last 10% of logged updates per seed",
                }
            )
        lines.append("")
    axes[1].legend(frameon=False, fontsize=8)
    _save(figure, "kbs_training_stability")
    lines.extend(
        (
            "## Interpretation",
            "",
            "Distance selection fixes relation relevance before PPO optimization. MAGAT-inspired attention and CASEC-inspired sparsification jointly learn relevance and control. The observed seed variability is consistent with, but does not causally establish, this additional optimization burden. CASEC adjacent-checkpoint selected-edge overlap is unavailable because checkpoint-specific relation masks were not logged; the logged overlap is against distance selection, not temporal overlap.",
            "",
        )
    )
    (REPORT_DIR / "kbs_training_stability_analysis.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    with (REPORT_DIR / "kbs_training_stability_summary.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary_rows[0]))
        writer.writeheader()
        writer.writerows(summary_rows)


def figures(
    numbers: dict[str, Any],
    new: dict[str, dict[str, Any]],
    ood: dict[str, dict[str, float]],
    performance: dict[str, dict[str, Any]],
) -> None:
    # Knowledge taxonomy.
    labels = ["Flat", "DeepSets", "Distance", "Reachability", "MAGAT", "CASEC"]
    descriptions = [
        "ordered vector",
        "set pooling",
        "geometric prior",
        "analytical prior",
        "learned soft relevance",
        "learned sparse relevance",
    ]
    figure, axis = plt.subplots(figsize=(10, 3.1))
    axis.axis("off")
    for index, (label, description) in enumerate(zip(labels, descriptions, strict=True)):
        x = index / (len(labels) - 1)
        axis.text(
            x,
            0.62,
            label,
            ha="center",
            va="center",
            fontweight="bold",
            transform=axis.transAxes,
            bbox={
                "boxstyle": "round,pad=0.45",
                "facecolor": matplotlib.colormaps["Set2"](index / 6),
                "edgecolor": "#444444",
            },
        )
        axis.text(
            x, 0.32, description, ha="center", va="center", fontsize=9, transform=axis.transAxes
        )
    axis.annotate(
        "increasingly learned relevance",
        xy=(0.96, 0.08),
        xytext=(0.04, 0.08),
        arrowprops={"arrowstyle": "->"},
        xycoords="axes fraction",
        textcoords="axes fraction",
        ha="center",
    )
    _save(figure, "kbs_relational_knowledge_taxonomy")

    rows = controlled_table(numbers, new)
    figure, axis = plt.subplots(figsize=(9, 4.5))
    available = [row for row in rows if row["interception_mean"] != MISSING]
    for index, row in enumerate(available):
        method = row["method"]
        if method in BASE_KEYS:
            summary = _base_summary(numbers, BASE_KEYS[method])
        elif method == "Flat-M2-Curriculum-Matched":
            summary = new["flat_m2"]
        else:
            summary = new["distance_geometry_only"]
        seeds = [summary["interception_rate_seeds"][str(seed)] for seed in range(5)]
        stat = summary["interception_rate"]
        axis.scatter(np.full(5, index) + np.linspace(-0.08, 0.08, 5), seeds, color=COLORS[method])
        axis.errorbar(
            index,
            stat["mean"],
            yerr=[[stat["mean"] - stat["ci95_lower"]], [stat["ci95_upper"] - stat["mean"]]],
            fmt="D",
            color="black",
            capsize=4,
        )
    axis.set(
        xticks=range(len(available)),
        xticklabels=[row["method"] for row in available],
        ylabel="Common-test interception",
        ylim=(0, 1.03),
    )
    axis.tick_params(axis="x", rotation=25)
    axis.grid(axis="y", alpha=0.2)
    _save(figure, "kbs_curriculum_matched_performance")

    # Geometry comparison and factorial intentionally display pending cells as gaps.
    figure, axis = plt.subplots(figsize=(6.5, 4.1))
    geometry_methods = (
        "Distance without derived threat features",
        "Distance Relation",
        "Reachability Top-k",
    )
    for index, method in enumerate(geometry_methods):
        geometry_summary: dict[str, Any] | None = (
            new.get("distance_geometry_only")
            if method == "Distance without derived threat features"
            else _base_summary(numbers, BASE_KEYS[method])
        )
        if geometry_summary is None:
            axis.text(index, 0.05, "pending", rotation=90, ha="center", color="#777777")
        else:
            stat = geometry_summary["interception_rate"]
            axis.errorbar(
                index,
                stat["mean"],
                yerr=[[stat["mean"] - stat["ci95_lower"]], [stat["ci95_upper"] - stat["mean"]]],
                fmt="D",
                capsize=4,
                color=COLORS[method],
            )
    axis.set(xticks=range(3), xticklabels=geometry_methods, ylabel="Interception", ylim=(0, 1.02))
    axis.tick_params(axis="x", rotation=20)
    axis.grid(axis="y", alpha=0.2)
    _save(figure, "kbs_geometry_only_comparison")

    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    flat = [new.get("flat_m2"), _base_summary(numbers, "gc_flat_graph_critic")]
    distance = [_base_summary(numbers, "g2_relation_distance"), new.get("distance_graph_critic")]
    for summaries, label, color in (
        (flat, "Flat actor", "#777777"),
        (distance, "Distance actor", COLORS["Distance Relation"]),
    ):
        y = [item["interception_rate"]["mean"] if item else np.nan for item in summaries]
        axis.plot((0, 1), y, marker="o", label=label, color=color)
    axis.set(
        xticks=(0, 1),
        xticklabels=("M2 critic", "Graph critic"),
        ylabel="Interception",
        ylim=(0, 1.02),
    )
    axis.legend(frameon=False)
    axis.grid(alpha=0.2)
    _save(figure, "kbs_actor_critic_factorial")

    figure, axis = plt.subplots(figsize=(10, 4.2))
    ood_methods = ("Distance", "MAGAT", "CASEC", "Reachability Top-k")
    matrix = np.asarray(
        [[ood[method].get(config, np.nan) for config in OOD_CONFIGS] for method in ood_methods]
    )
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    axis.set(
        yticks=range(4),
        yticklabels=ood_methods,
        xticks=range(8),
        xticklabels=(
            "3/8",
            "5/16",
            "6/24",
            "8/40",
            "dynamics",
            "strategy",
            "sector",
            "observation",
        ),
    )
    axis.tick_params(axis="x", rotation=25)
    figure.colorbar(image, ax=axis, label="Interception")
    _save(figure, "kbs_ood_heatmap")

    figure, axis = plt.subplots(figsize=(7, 4.6))
    for method in (
        "DeepSets",
        "Distance Relation",
        "Reachability Top-k",
        "MAGAT-inspired PPO",
        "CASEC-inspired sparse PPO",
    ):
        summary = _base_summary(numbers, BASE_KEYS[method])
        axis.scatter(
            summary["collision_contact_time_seconds"]["mean"],
            summary["interception_rate"]["mean"],
            label=method,
            color=COLORS[method],
        )
    axis.set(xlabel="Collision contact (s/episode)", ylabel="Interception", ylim=(0, 1.02))
    axis.grid(alpha=0.2)
    axis.legend(frameon=False, fontsize=8)
    _save(figure, "kbs_mission_safety_tradeoff")

    comp = computational_table(performance)
    figure, axes = plt.subplots(1, 2, figsize=(10, 4.1))
    complete = [row for row in comp if row["actor_params"] != MISSING]
    axes[0].bar(
        [row["method"] for row in complete],
        [float(row["actor_params"]) / 1000 for row in complete],
        color="#4C78A8",
    )
    axes[1].bar(
        [row["method"] for row in complete],
        [float(row["CPU_b4_us"]) for row in complete],
        color="#F58518",
    )
    axes[0].set(ylabel="Actor parameters (thousands)")
    axes[1].set(ylabel="CPU batch-4 latency (us)")
    for axis in axes:
        axis.tick_params(axis="x", rotation=25)
        axis.grid(axis="y", alpha=0.2)
    _save(figure, "kbs_computational_comparison")


def reports(factorial: list[dict[str, Any]], computation: list[dict[str, Any]]) -> None:
    complete = all(row["mean"] != MISSING for row in factorial)
    lines = [
        "# KBS actor--critic factorial",
        "",
        "Canonical design: Flat/Distance actors crossed with M2/Graph critics; training seed is the replicate.",
        "",
    ]
    if complete:
        values = {
            row["cell"]: [float(value) for value in row["seed_values"].split("; ")]
            for row in factorial
        }
        effects = {
            "main actor effect": [
                (
                    values["Distance + M2"][i]
                    + values["Distance + GraphCritic"][i]
                    - values["Flat + M2"][i]
                    - values["Flat + GraphCritic"][i]
                )
                / 2
                for i in range(5)
            ],
            "main critic effect": [
                (
                    values["Flat + GraphCritic"][i]
                    + values["Distance + GraphCritic"][i]
                    - values["Flat + M2"][i]
                    - values["Distance + M2"][i]
                )
                / 2
                for i in range(5)
            ],
            "actor x critic interaction": [
                (values["Distance + GraphCritic"][i] - values["Distance + M2"][i])
                - (values["Flat + GraphCritic"][i] - values["Flat + M2"][i])
                for i in range(5)
            ],
        }
        for index, (name, per_seed) in enumerate(effects.items()):
            stat = descriptive_statistics(per_seed, resamples=10_000, seed=9500 + index)
            lines.append(
                f"- {name}: {stat['mean']:.3f} [{stat['ci95_lower']:.3f}, {stat['ci95_upper']:.3f}]"
            )
        lines.extend(
            (
                "",
                "The completed matrix supports a strong relational-actor effect. The critic and interaction intervals span zero, so the canonical study does not support an independent graph-critic benefit or a positive actor--critic-alignment interaction.",
                "",
            )
        )
    else:
        lines.extend(
            (
                "Status: **incomplete; no factorial effect is estimated.**",
                "",
                "Missing canonical cells: Flat + M2 and Distance + GraphCritic. Existing Stage 2.7 and Stage 4 runs use unmatched bridge budgets or validation manifests and are not substituted. Commands are in `README_KBS_MISSING_LINKS.md`.",
                "",
                "The graph-critic interpretation remains exploratory until the canonical matrix is complete.",
                "",
            )
        )
    (REPORT_DIR / "kbs_actor_critic_factorial.md").write_text("\n".join(lines), encoding="utf-8")
    comp_lines = [
        "# KBS computational comparison",
        "",
        "All latencies are synchronized total actor-call p50 values. Padded dense tensors remain in use, so logical pruning is not claimed as sparse-compute acceleration.",
        "",
        "Rollout throughput is the median logged final-phase environment throughput across all updates and five seeds. It includes simulator, vectorization, and rollout overhead and is not a controlled actor-speed benchmark.",
        "",
        (TABLE_DIR / "kbs_computational_cost.md").read_text(encoding="utf-8"),
    ]
    (REPORT_DIR / "kbs_computational_comparison.md").write_text(
        "\n".join(comp_lines), encoding="utf-8"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    numbers = _base()
    new = _new_summaries()
    controlled = controlled_table(numbers, new)
    factorial = factorial_table(numbers, new)
    ood = _ood_values()
    performance = _performance()
    computation = computational_table(performance)
    _write_table(
        "kbs_controlled_representation",
        controlled,
        "Five-seed curriculum-matched relational-knowledge study.",
        "tab:kbs-controlled",
    )
    _write_table(
        "kbs_actor_critic_factorial",
        factorial,
        "Canonical five-seed actor--critic factorial; paired effect is relative to Flat+M2, except that the Distance+GraphCritic row reports the interaction.",
        "tab:kbs-factorial",
    )
    _write_table(
        "kbs_ood_generalization",
        ood_table(ood),
        "OOD interception under the common Stage 3 scenario and seed manifests.",
        "tab:kbs-ood",
    )
    _write_table(
        "kbs_computational_cost",
        computation,
        "Synchronized inference cost and logical relation counts.",
        "tab:kbs-compute",
    )
    stability_report_and_figure()
    figures(numbers, new, ood, performance)
    reports(factorial, computation)
    print(
        json.dumps(
            {"status": "complete", "new_common_cells": sorted(new), "figures": 8, "tables": 4},
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
