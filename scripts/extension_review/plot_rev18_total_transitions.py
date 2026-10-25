"""Validation interception against total transitions, including the bridge phase (rev18, M6).

Bridge points are validated in the bridge task and fixed-team points in the final task, so the
vertical line marks a task change. Fixed-team steps are offset by the 200,000-transition bridge.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = 200_000
RUNS = {  # label: (fixed-team run pattern, color); the bridge parent is read from its manifest
    "$k=1$": ("kbs_topk_k1_final_seed{s}", "#1769aa"),
    "$k=2$": ("stage3_relation_distance_final_seed{s}", "#238b45"),
    "$k=4$": ("kbs_topk_k4_final_seed{s}", "#e67e22"),
    "All-valid": ("kbs_topk_all_valid_final_seed{s}", "#c0392b"),
}


def parent_run(final_run: str) -> str:
    manifest = json.loads((ROOT / "runs" / final_run / "manifest.json").read_text())
    return manifest["transfer"]["parent_checkpoint"].split("/runs/")[1].split("/")[0]


def history(run: str, offset: int) -> tuple[np.ndarray, np.ndarray]:
    rows = sorted(csv.DictReader(open(ROOT / "runs" / run / "evaluation_metrics.csv")),
                  key=lambda r: int(r["global_step"]))
    steps = np.array([int(r["global_step"]) + offset for r in rows])
    return steps, np.array([float(r["mean_interception_rate"]) for r in rows])


def main() -> int:
    mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, ax = plt.subplots(figsize=(6.6, 2.9))
    for label, (final, color) in RUNS.items():
        curves = []
        for seed in range(5):
            run = final.format(s=seed)
            bs, bv = history(parent_run(run), 0)
            fs, fv = history(run, BRIDGE)
            curves.append((np.concatenate(([0], bs, fs)), np.concatenate(([np.nan], bv, fv))))
        steps = curves[0][0]
        values = np.vstack([c[1] for c in curves])
        mean, sd = np.nanmean(values, 0), np.nanstd(values, 0, ddof=1)
        ax.plot(steps[1:] / 1e6, mean[1:], color=color, lw=1.6, label=label, marker="o", ms=2.5)
        ax.fill_between(steps[1:] / 1e6, np.clip(mean - sd, 0, 1)[1:], np.clip(mean + sd, 0, 1)[1:],
                        color=color, alpha=0.12, lw=0)
    ax.axvline(BRIDGE / 1e6, color="#5f5e58", ls="--", lw=0.9)
    ax.text(BRIDGE / 1e6 - 0.012, 0.03, "bridge task", ha="right", fontsize=7, color="#5f5e58")
    ax.text(BRIDGE / 1e6 + 0.012, 0.03, "fixed-team task", ha="left", fontsize=7, color="#5f5e58")
    ax.set_xlabel("Total environment transitions (millions), bridge included")
    ax.set_ylabel("Validation interception")
    ax.set_ylim(0, 1.02)
    ax.set_xlim(0, 0.71)
    ax.grid(axis="y", color="#e4e3dc", lw=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.15))
    fig.tight_layout()
    out = ROOT / "paper/figs/kbs_rev18_total_transitions"
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
