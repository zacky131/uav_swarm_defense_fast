"""Plot full learning curves from bridge-end (t=0) through 5M fixed-team transitions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

COLORS = {
    "k1": "#1769aa",
    "k2": "#238b45",
    "k4": "#e67e22",
    "all": "#c0392b",
    "all_valid": "#c0392b",
}

LABELS = {
    "k1": "$k=1$ (Nearest prior)",
    "k2": "$k=2$",
    "k4": "$k=4$",
    "all": "All-valid (Dense)",
    "all_valid": "All-valid (Dense)",
}


def load_t0_evaluations(bridge_t0_dir: Path) -> dict[str, list[float]]:
    # Returns map condition -> list of seed interception rates at t=0
    cond_vals: dict[str, list[float]] = {}
    if not bridge_t0_dir.exists():
        return cond_vals

    for sub in sorted(bridge_t0_dir.iterdir()):
        if not sub.is_dir():
            continue
        agg_file = sub / "aggregate_metrics.json"
        if not agg_file.is_file():
            continue

        parts = sub.name.split("_seed")
        if len(parts) != 2:
            continue
        cond = parts[0]
        # Normalize all_valid -> all
        if cond == "all_valid":
            cond = "all"

        with agg_file.open("r", encoding="utf-8") as f:
            data = json.load(f)
        rate = data.get("mean_interception_rate")
        if rate is not None:
            cond_vals.setdefault(cond, []).append(float(rate))

    return cond_vals


def load_fixed_team_eval_curves(
    runs_dir: Path,
    conditions: list[str],
) -> dict[str, dict[int, pd.DataFrame]]:
    curves: dict[str, dict[int, pd.DataFrame]] = {}
    for cond in conditions:
        curves[cond] = {}
        for s in range(5):
            r_path = runs_dir / f"ext_long_{cond}_5m_seed{s}"
            eval_csv = r_path / "evaluation_metrics.csv"
            if eval_csv.is_file():
                df = pd.read_csv(eval_csv)
                if not df.empty and "global_step" in df.columns:
                    curves[cond][s] = df
    return curves


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bridge-t0", type=Path, required=True)
    parser.add_argument("--original-final", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    args.output.parent.mkdir(parents=True, exist_ok=True)

    conditions = ["k1", "k2", "k4", "all"]
    t0_data = load_t0_evaluations(args.bridge_t0)
    eval_curves = load_fixed_team_eval_curves(args.runs_dir, conditions)

    fig, ax = plt.subplots(figsize=(9.2, 5.4), dpi=300)

    for cond in conditions:
        color = COLORS.get(cond, "#333333")
        label = LABELS.get(cond, cond)
        t0_vals = t0_data.get(cond, [])
        histories = eval_curves.get(cond, {})

        # 1. Plot bridge-end / t=0 points
        if t0_vals:
            t0_mean = float(np.mean(t0_vals))
            t0_std = float(np.std(t0_vals, ddof=1)) if len(t0_vals) > 1 else 0.0
            ax.errorbar(
                0.0,
                t0_mean,
                yerr=t0_std,
                fmt="o",
                color=color,
                markersize=8,
                capsize=4,
                capthick=1.5,
                markeredgecolor="black",
                markeredgewidth=1.0,
                label=f"{label} (t=0 transfer)" if not histories else None,
                zorder=5,
            )

        if not histories:
            continue

        # Collect unique steps
        all_steps = [0.0]
        step_set = set()
        for df in histories.values():
            step_set.update(df["global_step"].tolist())
        all_steps.extend(sorted(step_set))
        step_grid = np.array(all_steps)

        # Build trajectory matrix including t=0
        trajectories = []
        for s, df in histories.items():
            s_steps = df["global_step"].values
            s_vals = df["mean_interception_rate"].values

            # t0 point for this seed
            seed_t0 = t0_vals[s] if s < len(t0_vals) else (t0_mean if t0_vals else s_vals[0])

            full_steps = np.concatenate([[0.0], s_steps])
            full_vals = np.concatenate([[seed_t0], s_vals])

            interp = np.interp(step_grid, full_steps, full_vals)
            trajectories.append(interp)

        traj_arr = np.array(trajectories)
        mean_curve = np.mean(traj_arr, axis=0)
        std_curve = np.std(traj_arr, axis=0)

        # Plot individual trajectories lightly
        for row in traj_arr:
            ax.plot(step_grid / 1e6, row, color=color, alpha=0.15, linewidth=0.9)

        # Plot mean curve
        ax.plot(step_grid / 1e6, mean_curve, color=color, linewidth=2.4, label=label)
        ax.fill_between(
            step_grid / 1e6,
            np.clip(mean_curve - std_curve, 0.0, 1.0),
            np.clip(mean_curve + std_curve, 0.0, 1.0),
            color=color,
            alpha=0.12,
        )

    # Highlight t=0 transition boundary
    ax.axvline(0.0, color="gray", linestyle=":", linewidth=1.2, alpha=0.7)
    ax.text(
        0.05,
        0.05,
        "Bridge End $\\rightarrow$ Final Env Transfer ($t=0$)",
        rotation=90,
        fontsize=9,
        color="#555555",
        transform=ax.get_xaxis_transform(),
        verticalalignment="bottom",
    )

    ax.set_xlabel("Fixed-Team Multi-Wave Transitions (Millions)", fontsize=11.5, fontweight="medium")
    ax.set_ylabel("Validation Interception Rate", fontsize=11.5, fontweight="medium")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(-0.15, 5.05)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=10, loc="lower right")
    ax.set_title(
        "Full Relation-Budget Trajectory (Bridge End Transfer $t=0$ to $5\\,\\mathrm{M}$ Transitions)",
        fontsize=12.5,
        pad=10,
    )

    fig.tight_layout()
    fig.savefig(args.output, dpi=300, bbox_inches="tight")
    pdf_out = args.output.with_suffix(".pdf")
    fig.savefig(pdf_out, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved full relation budget learning curve to {args.output} and {pdf_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
