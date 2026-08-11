#!/usr/bin/env python
"""Generate the six required MAGAT/CASEC comparison figures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
COLORS = {"MAGAT-inspired PPO": "#2878B5", "CASEC-inspired sparse PPO": "#D95319"}


def _save(figure: Any, output: Path, name: str) -> None:
    figure.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    figure.savefig(output / f"{name}.pdf", bbox_inches="tight")
    plt.close(figure)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--statistics", default="reports/magat_casec_comparison/magat_casec_statistics.json"
    )
    parser.add_argument("--evaluation", default="outputs/stage3/magat_casec_extension")
    parser.add_argument("--output", default="reports/magat_casec_comparison/figures")
    args = parser.parse_args()
    statistics = json.loads((REPOSITORY_ROOT / args.statistics).read_text(encoding="utf-8"))
    evaluation = REPOSITORY_ROOT / args.evaluation
    output = REPOSITORY_ROOT / args.output
    output.mkdir(parents=True, exist_ok=True)
    methods = list(COLORS)

    figure, axis = plt.subplots(figsize=(6.4, 4.2))
    for index, method in enumerate(methods):
        summary = statistics[method]
        points = [summary["seed_metrics"][str(seed)]["interception_rate"] for seed in range(5)]
        across = summary["across_training_seeds"]["interception_rate"]
        axis.scatter(
            np.full(5, index) + np.linspace(-0.08, 0.08, 5), points, color=COLORS[method], zorder=3
        )
        axis.errorbar(
            index,
            across["mean"],
            yerr=[[across["mean"] - across["ci95_lower"]], [across["ci95_upper"] - across["mean"]]],
            fmt="D",
            color="black",
            capsize=5,
        )
    axis.set_xticks(range(len(methods)), methods, rotation=12, ha="right")
    axis.set_ylabel("Interception rate")
    axis.grid(axis="y", alpha=0.25)
    _save(figure, output, "interception_seed_points_ci95")

    figure, axis = plt.subplots(figsize=(6.2, 4.2))
    for method in methods:
        seeds = statistics[method]["seed_metrics"]
        axis.scatter(
            [seeds[str(seed)]["collision_contact_time_seconds"] for seed in range(5)],
            [seeds[str(seed)]["interception_rate"] for seed in range(5)],
            label=method,
            color=COLORS[method],
        )
    axis.set_xlabel("Collision-contact time (s)")
    axis.set_ylabel("Interception rate")
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    _save(figure, output, "interception_vs_collision_contact")

    figure, axes = plt.subplots(1, 2, figsize=(9, 4))
    for method in methods:
        summary = statistics[method]
        axes[0].scatter(
            summary["actor_parameter_count"],
            summary["across_training_seeds"]["interception_rate"]["mean"],
            label=method,
            color=COLORS[method],
        )
        latency = [
            summary["seed_metrics"][str(seed)]["mean_actor_inference_seconds"] * 1e6
            for seed in range(5)
        ]
        axes[1].scatter(np.full(5, summary["actor_parameter_count"]), latency, color=COLORS[method])
    axes[0].set(xlabel="Actor parameters", ylabel="Mean interception")
    axes[1].set(xlabel="Actor parameters", ylabel="Inference latency (microseconds)")
    axes[0].legend(frameon=False)
    for axis in axes:
        axis.grid(alpha=0.25)
    _save(figure, output, "parameters_and_inference_latency")

    magat_path = (
        evaluation / "stage3_magat_inspired_final_seed0__best_mission" / "relation_diagnostics.json"
    )
    casec_path = (
        evaluation / "stage3_casec_inspired_final_seed0__best_mission" / "relation_diagnostics.json"
    )
    magat = json.loads(magat_path.read_text(encoding="utf-8"))
    casec = json.loads(casec_path.read_text(encoding="utf-8"))
    attention = np.asarray(magat["last_attention_weights"])[0]
    figure, axis = plt.subplots(figsize=(8, 3.5))
    image = axis.imshow(attention, aspect="auto", cmap="viridis", vmin=0)
    axis.set(
        xlabel="Local relation slot",
        ylabel="Attention head",
        title="MAGAT-inspired attention, fixed episode 6200",
    )
    figure.colorbar(image, ax=axis, label="Attention weight")
    _save(figure, output, "magat_attention")

    zeta = np.asarray(casec["last_zeta"])[0]
    selected = np.asarray(casec["last_selected_mask"])[0].astype(bool)
    figure, axis = plt.subplots(figsize=(8, 3.5))
    axis.scatter(np.arange(len(zeta)), zeta, c=np.where(selected, "#D95319", "#B8B8B8"))
    axis.set(
        xlabel="Local relation slot",
        ylabel=r"Importance $\zeta$",
        title="CASEC-inspired learned selection, fixed episode 6200",
    )
    axis.grid(alpha=0.25)
    _save(figure, output, "casec_selected_edges")

    overlaps = []
    for seed in range(5):
        path = (
            evaluation
            / f"stage3_casec_inspired_final_seed{seed}__best_mission"
            / "relation_diagnostics.json"
        )
        data = json.loads(path.read_text(encoding="utf-8"))
        selected = np.asarray(data["last_selected_mask"], dtype=bool)
        distance = np.asarray(data["last_distance_mask"], dtype=bool)
        overlaps.append(
            float(
                np.mean(
                    np.sum(selected & distance, axis=1)
                    / np.maximum(np.sum(selected | distance, axis=1), 1)
                )
            )
        )
    figure, axis = plt.subplots(figsize=(5.8, 3.8))
    axis.scatter(range(5), overlaps, color="#D95319")
    axis.axhline(
        np.mean(overlaps), color="black", linestyle="--", label=f"mean={np.mean(overlaps):.3f}"
    )
    axis.set(xlabel="Training seed", ylabel="Jaccard overlap", xticks=range(5), ylim=(0, 1.02))
    axis.legend(frameon=False)
    axis.grid(alpha=0.25)
    _save(figure, output, "casec_distance_selection_overlap")
    print(json.dumps({"status": "complete", "figure_directory": str(output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
