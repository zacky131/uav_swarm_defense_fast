"""Render the journal 3x4 same-scenario relation figure from frozen trace JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from scripts.kbs.common import ROOT

TRACE_ROOT = ROOT / "outputs/kbs_final_mechanism_ablations/qualitative"
FIGURE_STEM = ROOT / "paper/figs/kbs_same_scenario_relational_edges"
METHODS = ("k1", "k2", "all_valid")
LABELS = {"k1": r"Nearest $k=1$", "k2": r"Nearest $k=2$", "all_valid": "All valid"}
DEFAULT_STYLE: dict[str, Any] = {
    "defender_color": "#2166AC",
    "attacker_color": "#B2182B",
    "dd_edge_color": "#4D9221",
    "ad_edge_color": "#762A83",
    "interception_color": "#1B7837",
    "penetration_color": "#D6604D",
    "trajectory_alpha": 0.30,
    "tail_steps": 14,
    "edge_alpha": 0.58,
    "xlim": (-8.0, 105.0),
    "ylim": (-48.0, 48.0),
}


def load_frozen_traces(trace_root: Path = TRACE_ROOT) -> dict[str, dict[str, Any]]:
    """Load and verify the exact seed-6250 seed-0 qualitative traces."""
    traces = {
        method: json.loads((trace_root / f"{method}.json").read_text(encoding="utf-8"))
        for method in METHODS
    }
    if {int(payload["scenario_seed"]) for payload in traces.values()} != {6250}:
        raise RuntimeError("Figure 5 traces must all use frozen scenario seed 6250")
    expected = {
        "k1": "runs/kbs_topk_k1_final_seed0/checkpoints/best_mission.pt",
        "k2": "runs/stage3_relation_distance_final_seed0/checkpoints/best_mission.pt",
        "all_valid": "runs/kbs_topk_all_valid_final_seed0/checkpoints/best_mission.pt",
    }
    for method, checkpoint in expected.items():
        if traces[method]["checkpoint"] != checkpoint:
            raise RuntimeError(f"Figure 5 {method} trace does not use its frozen seed-0 policy")
    return traces


def _axes_style(axis: Any, style: dict[str, Any]) -> None:
    axis.axvline(0, color="black", lw=1.0, ls="--", alpha=0.75)
    axis.set_xlim(*style["xlim"])
    axis.set_ylim(*style["ylim"])
    axis.set_aspect("equal", adjustable="box")
    axis.tick_params(labelsize=7)
    axis.grid(alpha=0.12, lw=0.5)


def _full_episode(axis: Any, payload: dict[str, Any], style: dict[str, Any]) -> None:
    traces = payload["traces"]
    defenders = len(traces[0]["defender_positions"])
    attackers = len(traces[0]["attacker_positions"])
    for defender in range(defenders):
        path = np.asarray([trace["defender_positions"][defender] for trace in traces])
        axis.plot(
            path[:, 0],
            path[:, 1],
            color=style["defender_color"],
            lw=1.0,
            alpha=style["trajectory_alpha"],
        )
    for attacker in range(attackers):
        path = np.asarray(
            [
                trace["attacker_positions"][attacker]
                for trace in traces
                if trace["attacker_spawned"][attacker]
            ]
        )
        if len(path) > 1:
            axis.plot(
                path[:, 0],
                path[:, 1],
                color=style["attacker_color"],
                lw=0.8,
                ls="--",
                alpha=style["trajectory_alpha"],
            )
    for event in payload["events"]:
        interception = event["type"] == "interception"
        axis.scatter(
            *event["position"],
            marker="x" if interception else "s",
            s=22,
            linewidths=1.2,
            facecolors="none" if not interception else style["interception_color"],
            edgecolors=style["penetration_color"] if not interception else None,
            color=style["interception_color"] if interception else None,
            zorder=5,
        )
    metrics = payload["metrics"]
    axis.text(
        0.03,
        0.04,
        f"{int(metrics['interceptions'])}/12 intercepted\n{int(metrics['penetrations'])} penetrated",
        transform=axis.transAxes,
        fontsize=7,
        va="bottom",
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.5},
    )


def _snapshot(axis: Any, payload: dict[str, Any], fraction: float, style: dict[str, Any]) -> None:
    traces = payload["traces"]
    index = round(fraction * (len(traces) - 1))
    snapshot = traces[index]
    tail_start = max(0, index - int(style["tail_steps"]))
    tail = traces[tail_start : index + 1]
    defender_positions = np.asarray(snapshot["defender_positions"])
    attacker_positions = np.asarray(snapshot["attacker_positions"])
    defender_active = np.asarray(snapshot["defender_active"], dtype=bool)
    attacker_active = np.asarray(snapshot["attacker_active"], dtype=bool)
    for defender in np.flatnonzero(defender_active):
        path = np.asarray([trace["defender_positions"][defender] for trace in tail])
        axis.plot(path[:, 0], path[:, 1], color=style["defender_color"], alpha=0.33, lw=0.8)
    for attacker in np.flatnonzero(attacker_active):
        path = np.asarray([trace["attacker_positions"][attacker] for trace in tail])
        axis.plot(
            path[:, 0], path[:, 1], color=style["attacker_color"], alpha=0.28, lw=0.7, ls="--"
        )
    for first, second in snapshot["dd_edges"]:
        points = defender_positions[[first, second]]
        axis.plot(
            points[:, 0],
            points[:, 1],
            color=style["dd_edge_color"],
            alpha=style["edge_alpha"],
            lw=0.75,
        )
    for defender, attacker in snapshot["ad_edges"]:
        if not attacker_active[attacker]:
            continue
        points = np.vstack((defender_positions[defender], attacker_positions[attacker]))
        axis.plot(
            points[:, 0],
            points[:, 1],
            color=style["ad_edge_color"],
            alpha=style["edge_alpha"],
            lw=0.75,
        )
    axis.scatter(
        defender_positions[defender_active, 0],
        defender_positions[defender_active, 1],
        marker="o",
        s=16,
        color=style["defender_color"],
        zorder=4,
    )
    axis.scatter(
        attacker_positions[attacker_active, 0],
        attacker_positions[attacker_active, 1],
        marker="^",
        s=15,
        color=style["attacker_color"],
        zorder=4,
    )
    axis.text(
        0.03,
        0.04,
        f"t = {float(snapshot['time']):.1f} s",
        transform=axis.transAxes,
        fontsize=7,
        bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.2},
    )


def plot_same_scenario(
    *,
    style_overrides: dict[str, Any] | None = None,
    output_stem: Path = FIGURE_STEM,
) -> tuple[Any, dict[str, dict[str, Any]]]:
    """Build and export the verified 3x4 journal figure."""
    style = {**DEFAULT_STYLE, **(style_overrides or {})}
    payloads = load_frozen_traces()
    fig, axes = plt.subplots(3, 4, figsize=(12.0, 8.15), sharex=True, sharey=True)
    fractions = (0.25, 0.50, 0.75)
    for row, method in enumerate(METHODS):
        payload = payloads[method]
        _full_episode(axes[row, 0], payload, style)
        for column, fraction in enumerate(fractions, start=1):
            _snapshot(axes[row, column], payload, fraction, style)
        axes[row, 0].set_ylabel(f"{LABELS[method]}\ny-position", fontsize=8.5)
    column_titles = ("Full episode", "25% snapshot", "50% snapshot", "75% snapshot")
    for column, title in enumerate(column_titles):
        axes[0, column].set_title(title, fontsize=9.5)
    for axis in axes.flat:
        _axes_style(axis, style)
    for column in range(4):
        axes[-1, column].set_xlabel("x-position", fontsize=8.5)
    legend = (
        Line2D([], [], color=style["defender_color"], marker="o", lw=1, label="Defender"),
        Line2D([], [], color=style["attacker_color"], marker="^", ls="--", lw=1, label="Attacker"),
        Line2D([], [], color=style["dd_edge_color"], lw=1.5, label="Retained DD relation"),
        Line2D([], [], color=style["ad_edge_color"], lw=1.5, label="Retained AD relation"),
        Line2D([], [], color=style["interception_color"], marker="x", lw=0, label="Interception"),
        Line2D([], [], color=style["penetration_color"], marker="s", lw=0, label="Penetration"),
        Line2D([], [], color="black", ls="--", lw=1, label="Protected line"),
    )
    fig.legend(handles=legend, loc="lower center", ncol=4, frameon=False, fontsize=8)
    fig.suptitle("Frozen seed-0 policies on scenario seed 6250", fontsize=11)
    fig.subplots_adjust(left=0.075, right=0.995, top=0.93, bottom=0.115, wspace=0.10, hspace=0.12)
    output_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_stem.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(output_stem.with_suffix(".png"), dpi=400, bbox_inches="tight")
    return fig, payloads


def main() -> int:
    figure, payloads = plot_same_scenario()
    plt.close(figure)
    print(
        json.dumps(
            {
                "scenario_seed": 6250,
                "layout": "3x4",
                "outcomes": {
                    method: {
                        "interceptions": int(payload["metrics"]["interceptions"]),
                        "penetrations": int(payload["metrics"]["penetrations"]),
                    }
                    for method, payload in payloads.items()
                },
                "outputs": [
                    FIGURE_STEM.with_suffix(".pdf").relative_to(ROOT).as_posix(),
                    FIGURE_STEM.with_suffix(".png").relative_to(ROOT).as_posix(),
                ],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
