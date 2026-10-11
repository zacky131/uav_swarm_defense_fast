"""Plot long-horizon convergence curves and generate convergence statistics (Experiment B)."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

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


def load_long_eval_metrics(results_dir: Path, cond: str) -> dict[int, dict[str, Any]]:
    # In results_dir: folders like k1_seed0, k2_seed1, all_seed2, etc.
    seed_data = {}
    for sub in results_dir.glob(f"{cond}_seed*"):
        try:
            seed = int(sub.name.split("_seed")[1])
        except ValueError:
            continue
        agg_file = sub / "aggregate_metrics.json"
        if agg_file.is_file():
            with agg_file.open("r", encoding="utf-8") as f:
                seed_data[seed] = json.load(f)
    return seed_data


def load_training_and_eval_histories(
    runs_dir: Path,
    cond: str,
) -> tuple[dict[int, pd.DataFrame], dict[int, pd.DataFrame]]:
    eval_histories: dict[int, pd.DataFrame] = {}
    diag_histories: dict[int, pd.DataFrame] = {}

    for seed in range(5):
        run_name = f"ext_long_{cond}_5m_seed{seed}"
        run_path = runs_dir / run_name
        if not run_path.is_dir():
            continue

        eval_csv = run_path / "evaluation_metrics.csv"
        if eval_csv.is_file():
            df = pd.read_csv(eval_csv)
            if not df.empty and "global_step" in df.columns:
                eval_histories[seed] = df

        diag_csv = run_path / "training_diagnostics.csv"
        if diag_csv.is_file():
            df_diag = pd.read_csv(diag_csv)
            if not df_diag.empty and "transition" in df_diag.columns:
                diag_histories[seed] = df_diag

    return eval_histories, diag_histories


def compute_convergence_metrics(
    cond: str,
    eval_histories: dict[int, pd.DataFrame],
    test_metrics: dict[int, dict[str, Any]],
) -> dict[str, Any]:
    thresholds = [0.80, 0.90, 0.95]
    steps_to_thresh: dict[float, list[float]] = {t: [] for t in thresholds}
    best_vals = []
    final_vals = []

    for seed, df in eval_histories.items():
        if "mean_interception_rate" not in df.columns:
            continue
        steps = df["global_step"].values
        inter = df["mean_interception_rate"].values

        best_vals.append(float(np.max(inter)))
        final_vals.append(float(inter[-1]))

        for t in thresholds:
            reached = np.where(inter >= t)[0]
            if len(reached) > 0:
                steps_to_thresh[t].append(float(steps[reached[0]]))

    test_inter = [m["mean_interception_rate"] for m in test_metrics.values() if "mean_interception_rate" in m]
    test_perf = [m["perfect_defense_rate"] for m in test_metrics.values() if "perfect_defense_rate" in m]

    return {
        "condition": cond,
        "completed_training_seeds": len(eval_histories),
        "tested_seeds": len(test_metrics),
        "best_val_mean": float(np.mean(best_vals)) if best_vals else np.nan,
        "best_val_std": float(np.std(best_vals, ddof=1)) if len(best_vals) > 1 else 0.0,
        "final_val_mean": float(np.mean(final_vals)) if final_vals else np.nan,
        "final_val_std": float(np.std(final_vals, ddof=1)) if len(final_vals) > 1 else 0.0,
        "sealed_test_interception_mean": float(np.mean(test_inter)) if test_inter else np.nan,
        "sealed_test_interception_std": float(np.std(test_inter, ddof=1)) if len(test_inter) > 1 else 0.0,
        "sealed_test_perfect_defense_mean": float(np.mean(test_perf)) if test_perf else np.nan,
        "seeds_reaching_0.80": len(steps_to_thresh[0.80]),
        "mean_steps_to_0.80": float(np.mean(steps_to_thresh[0.80])) if steps_to_thresh[0.80] else np.nan,
        "seeds_reaching_0.90": len(steps_to_thresh[0.90]),
        "mean_steps_to_0.90": float(np.mean(steps_to_thresh[0.90])) if steps_to_thresh[0.90] else np.nan,
        "seeds_reaching_0.95": len(steps_to_thresh[0.95]),
        "mean_steps_to_0.95": float(np.mean(steps_to_thresh[0.95])) if steps_to_thresh[0.95] else np.nan,
    }


def plot_learning_curves(
    conditions: list[str],
    all_eval_histories: dict[str, dict[int, pd.DataFrame]],
    output_dir: Path,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=300)

    for cond in conditions:
        histories = all_eval_histories.get(cond, {})
        if not histories:
            continue

        # Common step points
        all_steps = sorted(set().union(*[df["global_step"].tolist() for df in histories.values()]))
        step_grid = np.array(all_steps)

        # Align values to step_grid
        aligned_vals = []
        for df in histories.values():
            interp = np.interp(step_grid, df["global_step"].values, df["mean_interception_rate"].values)
            aligned_vals.append(interp)

        aligned_arr = np.array(aligned_vals)  # shape: (n_seeds, n_steps)
        mean_curve = np.mean(aligned_arr, axis=0)
        std_curve = np.std(aligned_arr, axis=0)

        color = COLORS.get(cond, "#333333")
        label = LABELS.get(cond, cond)

        # Plot individual seeds lightly
        for seed_row in aligned_arr:
            ax.plot(step_grid / 1e6, seed_row, color=color, alpha=0.18, linewidth=1.0)

        # Plot mean and fill std
        ax.plot(step_grid / 1e6, mean_curve, color=color, label=label, linewidth=2.4)
        ax.fill_between(
            step_grid / 1e6,
            np.clip(mean_curve - std_curve, 0.0, 1.0),
            np.clip(mean_curve + std_curve, 0.0, 1.0),
            color=color,
            alpha=0.15,
        )

    ax.set_xlabel("Fixed-Team Transitions (Millions)", fontsize=12, fontweight="medium")
    ax.set_ylabel("Validation Interception Rate", fontsize=12, fontweight="medium")
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlim(0, 5.0)
    ax.grid(True, linestyle="--", alpha=0.35)
    ax.legend(frameon=True, facecolor="white", edgecolor="none", fontsize=10.5, loc="lower right")
    ax.set_title("Long-Horizon Convergence (5,000,000 Transitions)", fontsize=13, pad=10)

    fig.tight_layout()
    fig.savefig(output_dir / "long_convergence_interception.png", dpi=300, bbox_inches="tight")
    fig.savefig(output_dir / "long_convergence_interception.pdf", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved convergence plot to {output_dir / 'long_convergence_interception.png'}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", default=["k1", "k2", "k4", "all"])
    parser.add_argument("--runs-dir", type=Path, default=Path("runs"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    report_dir = Path("reports/extension_review")
    report_dir.mkdir(parents=True, exist_ok=True)

    all_eval_histories = {}
    summary_rows = []

    for cond in args.conditions:
        eval_hist, diag_hist = load_training_and_eval_histories(args.runs_dir, cond)
        test_metrics = load_long_eval_metrics(args.results_dir, cond)
        all_eval_histories[cond] = eval_hist

        stats = compute_convergence_metrics(cond, eval_hist, test_metrics)
        summary_rows.append(stats)

    plot_learning_curves(args.conditions, all_eval_histories, args.output_dir)

    summary_csv = report_dir / "long_convergence_summary.csv"
    if summary_rows:
        keys = list(summary_rows[0].keys())
        with summary_csv.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=keys)
            writer.writeheader()
            writer.writerows(summary_rows)
        print(f"Saved convergence statistics table to {summary_csv}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
