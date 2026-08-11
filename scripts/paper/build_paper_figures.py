"""Build publication figures from the completed five-seed paper-number bundle."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import load_json, write_json
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch

OOD_SOURCE = "outputs/stage3/ood_summary.json"
SPARSITY_SOURCE = "outputs/stage3/sparsity/sparsity_summary.json"

COLORS = {
    "blue": "#1769aa",
    "orange": "#e67e22",
    "green": "#238b45",
    "red": "#c0392b",
    "purple": "#7d3c98",
    "gray": "#66717e",
    "light": "#eef3f7",
}


def _save(fig: plt.Figure, output: Path, name: str) -> None:
    fig.tight_layout()
    fig.savefig(output / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(output / f"{name}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def _box(
    axis: plt.Axes,
    xy: tuple[float, float],
    text: str,
    *,
    color: str,
    width: float = 1.7,
    height: float = 0.75,
) -> None:
    x, y = xy
    axis.add_patch(
        FancyBboxPatch(
            (x - width / 2, y - height / 2),
            width,
            height,
            boxstyle="round,pad=0.04",
            facecolor=color,
            edgecolor="#243447",
            linewidth=1.2,
        )
    )
    axis.text(x, y, text, ha="center", va="center", fontsize=8.5)


def _arrow(axis: plt.Axes, start: tuple[float, float], end: tuple[float, float]) -> None:
    axis.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>",
            mutation_scale=12,
            linewidth=1.2,
            color="#243447",
        )
    )


def _diagram_manifest(entries: list[dict[str, Any]], artifact: str, source_key: str) -> None:
    entries.append(
        {
            "key": f"figure.{Path(artifact).stem}.design",
            "metric": "diagram design",
            "method": "Distance relation",
            "training_seed": "not applicable",
            "evaluation_partition": "architecture/protocol metadata",
            "source_file": (
                "runs/stage3_relation_distance_final_seed0/manifest.json"
                if "protocol" not in artifact
                else "runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml"
            ),
            "source_column_or_key": source_key,
            "aggregation_rule": "schematic; no quantitative result encoded",
            "generated_artifact": artifact,
            "value": "schematic",
        }
    )


def _system_overview(output: Path, entries: list[dict[str, Any]]) -> None:
    fig, axis = plt.subplots(figsize=(10.5, 4.2))
    axis.set_xlim(0, 11)
    axis.set_ylim(0, 5)
    axis.axis("off")
    _box(
        axis, (1.0, 2.5), "Local observations\n(ego, teammates,\nattackers, asset)", color="#d9eaf7"
    )
    _box(axis, (3.25, 2.5), "Distance-pruned\nrelation graph", color="#fdebd0")
    _box(axis, (5.5, 2.5), "Shared graph actor", color="#d5f5e3")
    _box(axis, (7.75, 2.5), "Squashed Gaussian\nmotion policy", color="#e8daef")
    _box(axis, (10.0, 2.5), "Continuous defender\ncommands", color="#fadbd8")
    for start, end in (
        ((1.9, 2.5), (2.35, 2.5)),
        ((4.15, 2.5), (4.6, 2.5)),
        ((6.4, 2.5), (6.85, 2.5)),
        ((8.65, 2.5), (9.1, 2.5)),
    ):
        _arrow(axis, start, end)
    _box(
        axis, (5.5, 0.75), "Central team-value critic\n(training only)", color="#f4ecf7", width=2.3
    )
    _arrow(axis, (5.5, 1.15), (5.5, 2.05))
    axis.text(
        5.5,
        4.45,
        "Parameter-shared decentralized execution with centralized training",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, output, "system_overview")
    _diagram_manifest(entries, "paper/figures/system_overview.pdf", "graph_schema")


def _relation_graph(output: Path, entries: list[dict[str, Any]]) -> None:
    fig, axis = plt.subplots(figsize=(9.5, 5.2))
    axis.set_xlim(-0.5, 10)
    axis.set_ylim(-0.2, 6)
    axis.axis("off")
    nodes = {
        "ego": ((4.0, 3.0), COLORS["blue"], "Ego\ndefender"),
        "d1": ((1.4, 4.7), "#a9cce3", "Visible\nteammate"),
        "d2": ((1.4, 1.3), "#d5d8dc", "Masked\nteammate"),
        "a1": ((4.0, 5.1), "#f5b7b1", "Visible\nattacker"),
        "a2": ((4.0, 0.8), "#f5b7b1", "Visible\nattacker"),
        "a3": ((6.4, 4.6), "#d5d8dc", "Pruned\nattacker"),
    }
    for key, (xy, color, label) in nodes.items():
        axis.add_patch(Circle(xy, 0.55, facecolor=color, edgecolor="#243447", linewidth=1.2))
        axis.text(*xy, label, ha="center", va="center", fontsize=8)
        if key != "ego":
            style = "--" if key in {"d2", "a3"} else "-"
            axis.plot(
                [xy[0], nodes["ego"][0][0]],
                [xy[1], nodes["ego"][0][1]],
                style,
                color=COLORS["gray"] if style == "--" else COLORS["orange"],
                linewidth=1.4,
            )
    _box(axis, (8.35, 3.0), "Typed masked-mean\nmessage aggregation", color="#fdebd0", width=2.2)
    _arrow(axis, (4.6, 3.0), (7.2, 3.0))
    _box(axis, (8.35, 1.1), "Actor mean + log std", color="#d5f5e3", width=2.0)
    _arrow(axis, (8.35, 2.58), (8.35, 1.55))
    axis.text(
        4.7,
        5.8,
        "Local defender-attacker relation construction",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    axis.text(1.2, 5.65, "DD relation", color=COLORS["blue"], fontsize=8)
    axis.text(4.8, 5.25, "AD relation", color=COLORS["orange"], fontsize=8)
    axis.text(5.3, 0.15, "Dashed: invalid mask or outside distance top-k", fontsize=8)
    _save(fig, output, "relation_graph_construction")
    _diagram_manifest(
        entries, "paper/figures/relation_graph_construction.pdf", "graph_schema/relation_names"
    )


def _protocol(output: Path, entries: list[dict[str, Any]]) -> None:
    fig, axis = plt.subplots(figsize=(10.5, 3.0))
    axis.set_xlim(0, 11)
    axis.set_ylim(0, 3)
    axis.axis("off")
    labels = [
        ("Fixed-layout\ncurriculum", "#d9eaf7"),
        ("Fixed-team\nfine-tuning", "#d5f5e3"),
        ("Validation checkpoint\nselection", "#fdebd0"),
        ("Sealed in-distribution\ntest", "#fadbd8"),
        ("Frozen OOD\ntest", "#e8daef"),
    ]
    xs = np.linspace(1, 10, len(labels))
    for index, (x, (label, color)) in enumerate(zip(xs, labels, strict=True)):
        _box(axis, (float(x), 1.5), label, color=color, width=1.75)
        if index:
            _arrow(axis, (float(xs[index - 1]) + 0.9, 1.5), (float(x) - 0.9, 1.5))
    axis.text(
        5.5,
        2.65,
        "Frozen training and evaluation protocol",
        ha="center",
        fontsize=12,
        fontweight="bold",
    )
    _save(fig, output, "training_evaluation_protocol")
    _diagram_manifest(
        entries,
        "paper/figures/training_evaluation_protocol.pdf",
        "checkpoint_selection/final_test_seed_file",
    )


def _copy_series(
    entries: list[dict[str, Any]],
    base: dict[str, dict[str, Any]],
    keys: list[str],
    artifact: str,
) -> None:
    for key in keys:
        source = dict(base[key])
        source["key"] = f"figure.{Path(artifact).stem}.{key}"
        source["generated_artifact"] = artifact
        entries.append(source)


def _primary_plot(
    output: Path,
    primary: dict[str, Any],
    base: dict[str, dict[str, Any]],
    entries: list[dict[str, Any]],
) -> None:
    methods = [
        "f0_ippo_phaseb",
        "c1_m2_mappo",
        "s1_deepsets",
        "g2_relation_distance",
        "g4_reachability",
        "g5_reachability_topk",
        "magat_inspired_ppo",
        "casec_inspired_sparse_ppo",
        "gac_reachability_graph_critic",
    ]
    labels = [
        "Flat",
        "M2",
        "DeepSets",
        "Distance",
        "Reach.",
        "Reach. top-k",
        "MAGAT",
        "CASEC",
        "Graph A+C†",
    ]
    stats = primary["interception_rate"]
    means = np.array([stats[m]["across_training_seeds"]["mean"] for m in methods])
    lows = np.array([stats[m]["across_training_seeds"]["ci95_lower"] for m in methods])
    highs = np.array([stats[m]["across_training_seeds"]["ci95_upper"] for m in methods])
    fig, axis = plt.subplots(figsize=(10.2, 4.8))
    x = np.arange(len(methods))
    axis.errorbar(
        x,
        means,
        yerr=np.vstack([means - lows, highs - means]),
        fmt="o",
        color=COLORS["blue"],
        ecolor=COLORS["gray"],
        capsize=4,
        markersize=7,
        zorder=3,
    )
    for idx, method in enumerate(methods):
        values = list(stats[method]["training_seed_means"].values())
        offsets = np.linspace(-0.11, 0.11, len(values))
        axis.scatter(
            idx + offsets,
            values,
            s=22,
            facecolor="white",
            edgecolor=COLORS["orange"],
            zorder=4,
        )
    axis.set_xticks(x, labels, rotation=20, ha="right")
    axis.set_ylim(0, 1.02)
    axis.set_ylabel("Interception rate")
    axis.grid(axis="y", alpha=0.25)
    axis.set_title("Frozen common-test performance (training seed is replicate)")
    _save(fig, output, "primary_interception")
    keys = [
        f"primary.{method}.interception_rate.{field}"
        for method in methods
        for field in ("mean", "ci95_lower", "ci95_upper")
    ]
    _copy_series(entries, base, keys, "paper/figures/primary_interception.pdf")


def _safety_plot(
    output: Path,
    primary: dict[str, Any],
    base: dict[str, dict[str, Any]],
    entries: list[dict[str, Any]],
) -> None:
    methods = [
        "f0_ippo_phaseb",
        "c1_m2_mappo",
        "s1_deepsets",
        "g2_relation_distance",
        "g4_reachability",
        "g5_reachability_topk",
        "magat_inspired_ppo",
        "casec_inspired_sparse_ppo",
        "gac_reachability_graph_critic",
    ]
    labels = [
        "Flat",
        "M2",
        "DeepSets",
        "Distance",
        "Reach.",
        "Reach. top-k",
        "MAGAT",
        "CASEC",
        "Graph A+C†",
    ]
    stats = primary
    x = [
        stats["collision_contact_time_seconds"][m]["across_training_seeds"]["mean"] for m in methods
    ]
    y = [stats["interception_rate"][m]["across_training_seeds"]["mean"] for m in methods]
    fig, axis = plt.subplots(figsize=(7.2, 4.8))
    axis.scatter(
        x,
        y,
        s=55,
        c=[
            COLORS["blue"],
            COLORS["gray"],
            COLORS["green"],
            COLORS["red"],
            COLORS["purple"],
            COLORS["orange"],
            "#008c95",
            "#cc2f7a",
            "#111111",
        ],
    )
    for xv, yv, label in zip(x, y, labels, strict=True):
        axis.annotate(label, (xv, yv), xytext=(4, 5), textcoords="offset points", fontsize=8)
    axis.set_xlabel("Collision contact seconds per episode")
    axis.set_ylabel("Interception rate")
    axis.set_ylim(0, 1.0)
    axis.grid(alpha=0.25)
    axis.set_title("Mission-safety trade-off")
    _save(fig, output, "mission_safety_tradeoff")
    keys = [
        key
        for method in methods
        for key in (
            f"primary.{method}.interception_rate.mean",
            f"safety.{method}.collision_contact_time_seconds.mean",
        )
    ]
    _copy_series(entries, base, keys, "paper/figures/mission_safety_tradeoff.pdf")


def _ood_plot(
    output: Path,
    ood: dict[str, Any],
    base: dict[str, dict[str, Any]],
    entries: list[dict[str, Any]],
) -> None:
    configs = list(ood)
    methods = ["g2_relation_distance", "g5_reachability_topk", "assignment_policy"]
    labels = ["Distance", "Reach. top-k", "Hungarian"]
    values = np.zeros((len(methods), len(configs)))
    keys: list[str] = []
    for i, method in enumerate(methods):
        for j, config in enumerate(configs):
            row = ood[config][method]
            if "across_training_seed_statistics" in row:
                values[i, j] = row["across_training_seed_statistics"]["interception_rate"]["mean"]
            else:
                values[i, j] = row["scenario_means"]["interception_rate"]
            keys.append(f"ood.{config}.{method}.interception")
    fig, axis = plt.subplots(figsize=(10.5, 4.8))
    x = np.arange(len(configs))
    width = 0.24
    colors = [COLORS["blue"], COLORS["orange"], COLORS["gray"]]
    for i, (label, color) in enumerate(zip(labels, colors, strict=True)):
        axis.bar(x + (i - 1) * width, values[i], width, label=label, color=color)
    short = ["3/8", "5/16", "6/24", "8/40", "Dynamics", "Strategies", "Sector", "Obs. robust."]
    axis.set_xticks(x, short, rotation=25, ha="right")
    axis.set_ylim(0, 1.0)
    axis.set_ylabel("Interception rate")
    axis.legend(frameon=False, ncol=3)
    axis.grid(axis="y", alpha=0.25)
    axis.set_title("Frozen out-of-distribution evaluation")
    _save(fig, output, "ood_generalization")
    _copy_series(entries, base, keys, "paper/figures/ood_generalization.pdf")


def _seed_plot(
    output: Path,
    primary: dict[str, Any],
    base: dict[str, dict[str, Any]],
    entries: list[dict[str, Any]],
) -> None:
    methods = [
        "s1_deepsets",
        "g2_relation_distance",
        "g4_reachability",
        "g5_reachability_topk",
        "magat_inspired_ppo",
        "casec_inspired_sparse_ppo",
        "gac_reachability_graph_critic",
    ]
    labels = [
        "DeepSets",
        "Distance",
        "Reachability",
        "Reach. top-k",
        "MAGAT",
        "CASEC",
        "Graph A+C†",
    ]
    stats = primary["interception_rate"]
    fig, axis = plt.subplots(figsize=(8.5, 4.8))
    for idx, method in enumerate(methods):
        values = list(stats[method]["training_seed_means"].values())
        axis.plot(range(5), values, marker="o", linewidth=1.7, label=labels[idx])
    axis.set_xticks(range(5), [f"Seed {i}" for i in range(5)])
    axis.set_ylim(0, 1.0)
    axis.set_ylabel("Interception rate")
    axis.legend(frameon=False, ncol=2)
    axis.grid(alpha=0.25)
    axis.set_title("Training-seed stability")
    _save(fig, output, "seed_stability")
    keys = [
        key
        for method in methods
        for key in (
            f"primary.{method}.interception_rate.mean",
            *(f"primary.{method}.interception_rate.seed_{seed}" for seed in range(5)),
        )
    ]
    _copy_series(entries, base, keys, "paper/figures/seed_stability.pdf")


def _runtime_plot(
    output: Path,
    base: dict[str, dict[str, Any]],
    entries: list[dict[str, Any]],
) -> None:
    ids = ["f0_ippo", "s1_deepsets", "g2_relation_distance", "g4_reachability"]
    labels = ["Flat", "DeepSets", "Distance", "Reachability"]
    params = [base[f"runtime.{key}.actor_parameters"]["value"] / 1000 for key in ids]
    cpu = [base[f"runtime.{key}.cpu_b1_us"]["value"] for key in ids]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    colors = [COLORS["gray"], COLORS["green"], COLORS["blue"], COLORS["purple"]]
    axes[0].bar(labels, params, color=colors)
    axes[0].set_ylabel("Actor parameters (thousands)")
    axes[0].tick_params(axis="x", rotation=20)
    axes[0].grid(axis="y", alpha=0.25)
    axes[1].bar(labels, cpu, color=colors)
    axes[1].set_ylabel("CPU batch-1 latency (µs)")
    axes[1].tick_params(axis="x", rotation=20)
    axes[1].grid(axis="y", alpha=0.25)
    fig.suptitle("Model and inference cost")
    _save(fig, output, "runtime_comparison")
    keys = [
        key
        for method in ids
        for key in (
            f"runtime.{method}.actor_parameters",
            f"runtime.{method}.cpu_b1_us",
        )
    ]
    _copy_series(entries, base, keys, "paper/figures/runtime_comparison.pdf")


def _negative_plot(output: Path, entries: list[dict[str, Any]]) -> None:
    data = json.loads(Path(SPARSITY_SOURCE).read_text(encoding="utf-8"))
    edges = [row["retained_edges_per_actor_sample"] for row in data]
    latency = [1e6 * row["cuda_batch1_actor_p50_seconds"] for row in data]
    memory = [row["cuda_peak_allocated_bytes"] / 2**20 for row in data]
    labels = [row["label"] for row in data]
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 4.1))
    axes[0].plot(edges, latency, "o-", color=COLORS["red"])
    axes[1].plot(edges, memory, "o-", color=COLORS["purple"])
    for axis, ys in zip(axes, (latency, memory), strict=True):
        for x, y, label in zip(edges, ys, labels, strict=True):
            axis.annotate(label, (x, y), xytext=(3, 4), textcoords="offset points", fontsize=8)
        axis.set_xlabel("Retained logical edges / actor sample")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("CUDA batch-1 latency (µs)")
    axes[1].set_ylabel("CUDA peak memory (MiB)")
    fig.suptitle("Logical edge reduction does not imply physical compute savings")
    _save(fig, output, "negative_results")
    for index, row in enumerate(data):
        for metric in (
            "retained_edges_per_actor_sample",
            "cuda_batch1_actor_p50_seconds",
            "cuda_peak_allocated_bytes",
        ):
            entries.append(
                {
                    "key": f"figure.negative_results.{row['label']}.{metric}",
                    "metric": metric,
                    "method": f"Reachability top-k {row['label']}",
                    "training_seed": "diagnostic checkpoint",
                    "evaluation_partition": "Stage 3 sparsity diagnostic",
                    "source_file": SPARSITY_SOURCE,
                    "source_column_or_key": f"{index}/{metric}",
                    "aggregation_rule": "stored diagnostic summary",
                    "generated_artifact": "paper/figures/negative_results.pdf",
                    "value": row[metric],
                }
            )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--numbers", required=True)
    parser.add_argument("--source-manifest", required=True)
    parser.add_argument("--output-dir", required=True)
    args = parser.parse_args()
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    numbers = load_json(Path(args.numbers))
    manifest = load_json(Path(args.source_manifest))
    entries = manifest["entries"]
    base = {entry["key"]: entry for entry in entries}
    primary = numbers["primary"]
    ood = numbers["ood"]

    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
        }
    )
    _system_overview(output, entries)
    _relation_graph(output, entries)
    _protocol(output, entries)
    _primary_plot(output, primary, base, entries)
    _safety_plot(output, primary, base, entries)
    _ood_plot(output, ood, base, entries)
    _seed_plot(output, primary, base, entries)
    _runtime_plot(output, base, entries)
    _negative_plot(output, entries)
    write_json(Path(args.source_manifest), manifest)
    print(
        json.dumps(
            {"figures": 9, "formats": ["pdf", "png"], "manifest_entries": len(entries)}, indent=2
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
