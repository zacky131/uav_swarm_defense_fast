"""Generate final KBS uncertainty, workload, stability, safety, and realtime artifacts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
from scipy.stats import spearmanr

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.kbs.common import OOD_CONFIGS, ROOT
from scripts.kbs.final_strengthening_common import (
    FIGURE_DIR,
    REPORT_DIR,
    five_seed_statistics,
    read_csv,
    write_table,
)
from uav_swarm_defense.config.loader import load_config

OOD_LABELS = (
    "3/8",
    "5/16",
    "6/24",
    "8/40",
    "dynamics/waves",
    "strategy shift",
    "sector",
    "observation",
)
METHOD_COLORS = {
    "Distance Relation": "#F58518",
    "MAGAT-inspired PPO": "#B279A2",
    "CASEC-inspired sparse PPO": "#E45756",
    "Reachability Top-k": "#54A24B",
    "Hungarian": "#7f7f7f",
}


def _number(value: Any) -> float:
    if value in (True, "True"):
        return 1.0
    if value in (False, "False"):
        return 0.0
    return float(value)


def _save(figure: Any, stem: str) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    figure.savefig(FIGURE_DIR / f"{stem}.pdf", bbox_inches="tight")
    plt.close(figure)


def _ood_seed_values() -> dict[str, dict[str, list[float]]]:
    payload = json.loads((ROOT / "outputs/stage3/ood_summary.json").read_text(encoding="utf-8"))
    result: dict[str, dict[str, list[float]]] = {
        method: {}
        for method in (
            "Distance Relation",
            "MAGAT-inspired PPO",
            "CASEC-inspired sparse PPO",
            "Reachability Top-k",
        )
    }
    stage_keys = {
        "Distance Relation": "g2_relation_distance",
        "Reachability Top-k": "g5_reachability_topk",
    }
    for method, stage_key in stage_keys.items():
        for condition in OOD_CONFIGS:
            seed_means = payload["configurations"][condition][stage_key]["training_seed_means"]
            result[method][condition] = [
                float(seed_means[str(seed)]["interception_rate"]) for seed in range(5)
            ]
    for slug, method in (("magat", "MAGAT-inspired PPO"), ("casec", "CASEC-inspired sparse PPO")):
        for condition in OOD_CONFIGS:
            rows = read_csv(ROOT / f"outputs/kbs/ood/{condition}/{slug}/paired_episode_metrics.csv")
            result[method][condition] = []
            for seed in range(5):
                policy = f"stage3_{slug}_inspired_final_seed{seed}__best_mission"
                selected = [row for row in rows if row["policy"] == policy]
                if len(selected) != 100:
                    raise RuntimeError(f"expected 100 OOD episodes for {condition} {policy}")
                result[method][condition].append(
                    float(np.mean([_number(row["interception_rate"]) for row in selected]))
                )
    return result


def ood_uncertainty() -> None:
    values = _ood_seed_values()
    rows: list[dict[str, Any]] = []
    for condition_index, (condition, condition_label) in enumerate(
        zip(OOD_CONFIGS, OOD_LABELS, strict=True)
    ):
        for method_index, method in enumerate(values):
            stat = five_seed_statistics(
                values[method][condition], seed=16100 + condition_index * 10 + method_index
            )
            rows.append(
                {
                    "condition": condition_label,
                    "method": method,
                    "seed_means": "; ".join(f"{value:.3f}" for value in values[method][condition]),
                    "mean": f"{stat['mean']:.3f}",
                    "sample_SD": f"{stat['standard_deviation']:.3f}",
                    "95%_bootstrap_CI": f"[{stat['ci95_lower']:.3f}, {stat['ci95_upper']:.3f}]",
                }
            )
    write_table(
        "kbs_ood_with_uncertainty",
        rows,
        "Population/workload and environment generalization with training-seed uncertainty.",
        "tab:kbs-ood-uncertainty",
    )
    methods = list(values)
    matrix = np.asarray(
        [[np.mean(values[method][condition]) for condition in OOD_CONFIGS] for method in methods]
    )
    deviations = np.asarray(
        [
            [np.std(values[method][condition], ddof=1) for condition in OOD_CONFIGS]
            for method in methods
        ]
    )
    figure, axis = plt.subplots(figsize=(11.2, 4.6))
    image = axis.imshow(matrix, vmin=0, vmax=1, cmap="viridis", aspect="auto")
    for row_index in range(len(methods)):
        for column_index in range(len(OOD_CONFIGS)):
            color = "white" if matrix[row_index, column_index] < 0.62 else "black"
            axis.text(
                column_index,
                row_index,
                f"{matrix[row_index, column_index]:.2f}\n±{deviations[row_index, column_index]:.2f}",
                ha="center",
                va="center",
                fontsize=7.5,
                color=color,
            )
    axis.set(xticks=range(8), xticklabels=OOD_LABELS, yticks=range(4), yticklabels=methods)
    axis.tick_params(axis="x", rotation=25)
    figure.colorbar(image, ax=axis, label="Mean interception rate")
    _save(figure, "kbs_ood_heatmap")

    comparisons = [method for method in methods if method != "Distance Relation"]
    paired_rows = []
    figure, axes = plt.subplots(1, 3, figsize=(12.5, 3.8), sharey=True)
    for axis, other in zip(axes, comparisons, strict=True):
        means, lowers, uppers = [], [], []
        for condition_index, (condition, label) in enumerate(
            zip(OOD_CONFIGS, OOD_LABELS, strict=True)
        ):
            differences = np.asarray(values["Distance Relation"][condition]) - np.asarray(
                values[other][condition]
            )
            stat = five_seed_statistics(differences.tolist(), seed=16400 + condition_index)
            means.append(stat["mean"])
            lowers.append(stat["mean"] - stat["ci95_lower"])
            uppers.append(stat["ci95_upper"] - stat["mean"])
            paired_rows.append(
                {
                    "condition": label,
                    "comparison": f"Distance - {other}",
                    "paired_seed_differences": "; ".join(f"{value:.3f}" for value in differences),
                    "mean_difference": f"{stat['mean']:.3f}",
                    "95%_bootstrap_CI": f"[{stat['ci95_lower']:.3f}, {stat['ci95_upper']:.3f}]",
                }
            )
        x = np.arange(8)
        axis.errorbar(
            x, means, yerr=[lowers, uppers], fmt="o", color=METHOD_COLORS[other], capsize=3
        )
        axis.axhline(0, color="black", lw=0.8)
        axis.set(
            xticks=x, xticklabels=OOD_LABELS, title=f"Distance - {other.split('-')[0].strip()}"
        )
        axis.tick_params(axis="x", rotation=55, labelsize=7)
    axes[0].set_ylabel("Paired training-seed difference")
    _save(figure, "kbs_ood_paired_differences")
    with (REPORT_DIR / "kbs_ood_paired_differences.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired_rows[0]))
        writer.writeheader()
        writer.writerows(paired_rows)


def population_characterization() -> None:
    rows = []
    for condition, label in zip(OOD_CONFIGS[:4], OOD_LABELS[:4], strict=True):
        relative = Path(f"configs/stage3/{condition}.yaml")
        config = load_config(ROOT / relative)
        metrics = read_csv(ROOT / f"outputs/stage3/ood/{condition}/paired_episode_metrics.csv")
        distance_rows = [
            row for row in metrics if row["policy"].startswith("stage3_relation_distance")
        ]
        final_spawn_time = max(
            float(wave.start_time + wave.duration) for wave in config.spawn.waves
        )
        rows.append(
            {
                "condition": label,
                "defenders": config.defenders.max_count,
                "attackers": config.attackers.episode_total,
                "attackers_per_defender": f"{config.attackers.episode_total / config.defenders.max_count:.3f}",
                "horizon_s": f"{config.simulation.dt * config.simulation.max_steps:.1f}",
                "waves": len(config.spawn.waves),
                "scheduled_arrival_rate_per_s": f"{config.attackers.episode_total / final_spawn_time:.3f}",
                "mean_simultaneous_active_attackers": "not logged historically",
                "mean_observed_peak_active_attackers": f"{np.mean([_number(row['max_simultaneous_attackers']) for row in distance_rows]):.3f}",
                "mean_active_defenders": f"{np.mean([_number(row['mean_active_defenders']) for row in distance_rows]):.3f}",
                "mean_interception_opportunities": f"{np.mean([_number(row['total_attackers_spawned']) for row in distance_rows]):.3f}",
            }
        )
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    with (REPORT_DIR / "kbs_population_workload_characterization.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _common_episode_rows() -> list[dict[str, str]]:
    paths = (
        ROOT / "outputs/stage3/five_seed_completion/paired_episode_metrics.csv",
        ROOT / "outputs/stage3/magat_casec_extension/paired_episode_metrics.csv",
        ROOT / "outputs/kbs/common_test/paired_episode_metrics.csv",
    )
    return [row for path in paths for row in read_csv(path)]


def mission_safety() -> dict[str, list[float]]:
    methods = {
        "Flat-M2-Curriculum-Matched": "kbs_flat_m2_final_seed{seed}__best_mission",
        "DeepSets": "stage3_deepsets_final_seed{seed}__best_mission",
        "Distance without derived threat features": "kbs_distance_geometry_only_final_seed{seed}__best_mission",
        "Distance Relation": "stage3_relation_distance_final_seed{seed}__best_mission",
        "Reachability Top-k": "stage3_reachability_topk_final_seed{seed}__best_mission",
        "MAGAT-inspired PPO": "stage3_magat_inspired_final_seed{seed}__best_mission",
        "CASEC-inspired sparse PPO": "stage3_casec_inspired_final_seed{seed}__best_mission",
    }
    all_rows = _common_episode_rows()
    report_rows = []
    final_performance: dict[str, list[float]] = {}
    figure, axis = plt.subplots(figsize=(7.4, 5.2))
    for method, pattern in methods.items():
        interceptions, contacts = [], []
        for seed in range(5):
            selected = [row for row in all_rows if row["policy"] == pattern.format(seed=seed)]
            if len(selected) != 100:
                raise RuntimeError(f"missing common-test safety rows for {method} seed {seed}")
            metric = {
                "interception": float(
                    np.mean([_number(row["interception_rate"]) for row in selected])
                ),
                "collision_starts": float(
                    np.mean([_number(row["unique_collision_events"]) for row in selected])
                ),
                "collision_contact_s": float(
                    np.mean([_number(row["collision_contact_time_seconds"]) for row in selected])
                ),
                "episodes_with_collision": float(
                    np.mean([_number(row["episodes_with_collision"]) for row in selected])
                ),
                "minimum_separation": float(
                    np.mean(
                        [_number(row["minimum_defender_defender_separation"]) for row in selected]
                    )
                ),
                "boundary_contact_s": float(
                    np.mean([_number(row["boundary_contact_time_seconds"]) for row in selected])
                ),
            }
            interceptions.append(metric["interception"])
            contacts.append(metric["collision_contact_s"])
            report_rows.append({"method": method, "training_seed": seed, **metric})
        rho, p_value = spearmanr(interceptions, contacts)
        for row in report_rows[-5:]:
            row["spearman_interception_vs_contact_rho_n5"] = f"{rho:.3f}"
            row["spearman_p_descriptive"] = f"{p_value:.3f}"
        final_performance[method] = interceptions
        axis.scatter(contacts, interceptions, label=method, alpha=0.8, s=38)
    with (REPORT_DIR / "kbs_mission_safety_seed_analysis.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(report_rows[0]))
        writer.writeheader()
        writer.writerows(report_rows)
    axis.set(xlabel="Collision-contact seconds per episode", ylabel="Interception rate")
    axis.grid(alpha=0.25)
    axis.legend(fontsize=7, ncol=2)
    _save(figure, "kbs_mission_safety_seed_scatter")
    return final_performance


def training_stability(final_performance: dict[str, list[float]]) -> None:
    methods = {
        "Distance Relation": ("stage3_relation_distance_final_seed{seed}", []),
        "MAGAT-inspired PPO": (
            "stage3_magat_inspired_final_seed{seed}",
            ["attention_entropy", "attention_mean_maximum_weight"],
        ),
        "CASEC-inspired sparse PPO": (
            "stage3_casec_inspired_final_seed{seed}",
            [
                "casec_zeta_standard_deviation",
                "pairwise_proxy_prediction_error",
                "casec_distance_selection_overlap",
            ],
        ),
    }
    report = [
        "# Deep training-stability and selector analysis",
        "",
        "All correlations are descriptive Spearman correlations across exactly n=5 training seeds; no causal interpretation is made.",
        "",
    ]
    figure, axes = plt.subplots(1, 3, figsize=(13.0, 3.8), sharey=True)
    selector_records = []
    for axis, (method, (pattern, diagnostics)) in zip(axes, methods.items(), strict=True):
        for seed in range(5):
            run = ROOT / "runs" / pattern.format(seed=seed)
            training = read_csv(run / "training_metrics.csv")
            x = [float(row["global_step"]) for row in training]
            y = [float(row["interception_rate"]) for row in training]
            axis.plot(x, y, alpha=0.55, lw=1.0)
            for diagnostic in diagnostics:
                tail = training[max(0, int(len(training) * 0.8)) :]
                selector_records.append(
                    {
                        "method": method,
                        "seed": seed,
                        "diagnostic": diagnostic,
                        "tail_mean": float(np.mean([float(row[diagnostic]) for row in tail])),
                        "final_interception": final_performance[method][seed],
                    }
                )
        axis.set(title=method, xlabel="Environment transitions", ylim=(0, 1.02))
        axis.grid(alpha=0.2)
    axes[0].set_ylabel("Rollout interception")
    _save(figure, "kbs_training_stability")
    for method, (_, diagnostics) in methods.items():
        for diagnostic in diagnostics:
            selected = [
                record
                for record in selector_records
                if record["method"] == method and record["diagnostic"] == diagnostic
            ]
            rho, p_value = spearmanr(
                [record["tail_mean"] for record in selected],
                [record["final_interception"] for record in selected],
            )
            report.append(
                f"- {method}, `{diagnostic}`: rho={rho:.3f}, descriptive p={p_value:.3f}, n=5."
            )
    report.extend(
        (
            "",
            "Validation interception is available in each run's `evaluation_metrics.csv`. Adjacent-checkpoint CASEC edge-mask overlap is unavailable because checkpoint-specific masks were not logged; the recorded distance-selection overlap is analyzed instead.",
        )
    )
    (REPORT_DIR / "kbs_training_stability_deep_analysis.md").write_text(
        "\n".join(report) + "\n", encoding="utf-8"
    )
    diagnostics = sorted({str(record["diagnostic"]) for record in selector_records})
    figure, axes = plt.subplots(1, len(diagnostics), figsize=(3.2 * len(diagnostics), 3.4))
    for axis, diagnostic in zip(np.atleast_1d(axes), diagnostics, strict=True):
        selected = [record for record in selector_records if record["diagnostic"] == diagnostic]
        axis.scatter(
            [record["tail_mean"] for record in selected],
            [record["final_interception"] for record in selected],
            color="#4C78A8",
        )
        axis.set(
            title=diagnostic.replace("_", "\n"),
            xlabel="Final-20% mean",
            ylabel="Final interception",
        )
        axis.grid(alpha=0.2)
    _save(figure, "kbs_selector_diagnostics")


def realtime_budget() -> None:
    sources = {
        "DeepSets": ROOT / "outputs/kbs/performance/deepsets.json",
        "Distance Relation": ROOT / "outputs/kbs/performance/distance.json",
        "Reachability Top-k": ROOT / "outputs/stage3/performance/g5_reachability_topk.json",
        "MAGAT-inspired PPO": ROOT / "outputs/kbs/performance/magat.json",
        "CASEC-inspired sparse PPO": ROOT / "outputs/kbs/performance/casec.json",
    }
    relations = {
        "DeepSets": (23, "all valid pooled"),
        "Distance Relation": (23, "at most 4 vehicle + context"),
        "Reachability Top-k": (23, "at most 4 vehicle + context"),
        "MAGAT-inspired PPO": (23, "all valid softly weighted + context"),
        "CASEC-inspired sparse PPO": (23, "at most 4 vehicle + context"),
    }
    rows = []
    for method, source in sources.items():
        payload = json.loads(source.read_text(encoding="utf-8"))
        devices = payload["devices"]
        cpu1 = float(devices["cpu"]["actor"]["1"]["p50_total_batch_latency_seconds"])
        cpu4 = float(devices["cpu"]["actor"]["4"]["p50_total_batch_latency_seconds"])
        cuda = devices.get("cuda", {}).get("actor", {})
        cuda1 = float(cuda["1"]["p50_total_batch_latency_seconds"]) if cuda else float("nan")
        cuda4 = float(cuda["4"]["p50_total_batch_latency_seconds"]) if cuda else float("nan")
        checkpoint = Path(payload["checkpoint"])
        manifest = json.loads((checkpoint.parents[1] / "manifest.json").read_text(encoding="utf-8"))
        rows.append(
            {
                "method": method,
                "actor_parameters": manifest["actor_parameter_count"],
                "CPU_batch1_us": f"{cpu1 * 1e6:.1f}",
                "CPU_batch4_us": f"{cpu4 * 1e6:.1f}",
                "CUDA_batch1_us": f"{cuda1 * 1e6:.1f}" if cuda else "unavailable",
                "CUDA_batch4_us": f"{cuda4 * 1e6:.1f}" if cuda else "unavailable",
                "candidate_relations": relations[method][0],
                "retained_or_weighted_relations": relations[method][1],
                "CPU_batch4_control_period_fraction": f"{cpu4 / 0.2:.5f}",
                "CUDA_batch4_control_period_fraction": f"{cuda4 / 0.2:.5f}"
                if cuda
                else "unavailable",
            }
        )
    with (REPORT_DIR / "kbs_realtime_budget_analysis.csv").open(
        "w", newline="", encoding="utf-8"
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--section",
        choices=("all", "ood", "population", "safety", "stability", "realtime"),
        default="all",
    )
    args = parser.parse_args()
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    if args.section in {"all", "ood"}:
        ood_uncertainty()
    if args.section in {"all", "population"}:
        population_characterization()
    performance = mission_safety() if args.section in {"all", "safety", "stability"} else {}
    if args.section in {"all", "stability"}:
        training_stability(performance)
    if args.section in {"all", "realtime"}:
        realtime_budget()
    print(
        json.dumps(
            {
                "section": args.section,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
