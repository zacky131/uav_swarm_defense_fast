"""Relation-budget reliability figure (rev18): 5M validation curves and sealed-set outcomes per seed.

(a) Mean validation interception over the 20 training seeds of each 5M condition (five for k=2)
at shared logged transitions. (b) Sealed-set interception of every validation-selected policy;
the dashed line is the predefined working-policy criterion of 0.90.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
COLORS = {"k1": "#1769aa", "k2": "#238b45", "k4": "#e67e22", "all": "#c0392b"}
LABELS = {"k1": "$k=1$", "k2": "$k=2$", "k4": "$k=4$", "all": "All-valid"}


def run_5m(b: str, s: int) -> str:
    return f"ext_long_{b}_5m_seed{s}" if s < 5 or b == "k2" else f"rev18_mean_{b}_5m_seed{s}"


def history(run: str) -> dict[int, float]:
    rows = csv.DictReader(open(ROOT / "runs" / run / "evaluation_metrics.csv"))
    return {int(r["global_step"]): float(r["mean_interception_rate"]) for r in rows}


def main() -> int:
    analysis = json.loads((ROOT / "reports/extension_review/rev18/rev18_analysis.json").read_text())["conditions"]
    mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.0, 1.25]})
    for b in ("k1", "k2", "k4", "all"):
        hs = [history(run_5m(b, s)) for s in range(5 if b == "k2" else 20)]
        steps = sorted(set.intersection(*(set(h) for h in hs)))
        v = np.array([[h[t] for t in steps] for h in hs])
        m, sd = v.mean(0), v.std(0, ddof=1)
        x = np.array(steps) / 1e6
        ax.plot(x, m, color=COLORS[b], lw=1.5, label=f"{LABELS[b]} ($n={len(hs)}$)")
        ax.fill_between(x, np.clip(m - sd, 0, 1), np.clip(m + sd, 0, 1), color=COLORS[b], alpha=0.12, lw=0)
    ax.axhline(0.90, color="#5f5e58", ls="--", lw=0.8)
    ax.set_xlabel("Fixed-team transitions (millions)")
    ax.set_ylabel("Validation interception")
    ax.set_ylim(0, 1.02)
    ax.legend(frameon=False, loc="lower right", fontsize=7)
    ax.set_title("(a) 5M regime, validation", fontsize=8, loc="left")
    groups = [("5M_mean_k1", "k1", "5M"), ("5M_mean_k2", "k2", "5M"), ("5M_mean_k4", "k4", "5M"), ("5M_mean_all", "all", "5M"),
              ("500k_mean_k1", "k1", "500k"), ("500k_mean_k4", "k4", "500k"), ("500k_mean_all", "all", "500k"),
              ("500k_max_k4", "k4", "500k\nmax"), ("500k_max_all", "all", "500k\nmax")]
    rng = np.random.default_rng(0)
    for i, (key, b, regime) in enumerate(groups):
        c = analysis[key]
        y = np.array(c["seeds"])
        bx.scatter(i + rng.uniform(-0.18, 0.18, len(y)), y, s=9, color=COLORS[b], alpha=0.75, lw=0)
        bx.text(i, 1.035, f"{c['successes']}/{c['n']}", ha="center", fontsize=6.5)
    bx.axhline(0.90, color="#5f5e58", ls="--", lw=0.8)
    for x in (3.5, 6.5):
        bx.axvline(x, color="#c9c8c0", lw=0.6)
    bx.set_xticks(range(len(groups)))
    bx.set_xticklabels([f"{LABELS[b]}\n{r}" for _, b, r in groups], fontsize=6.3)
    bx.set_ylim(0, 1.09)
    bx.set_ylabel("Sealed-set interception")
    bx.set_title("(b) Sealed set, one point per training seed", fontsize=8, loc="left")
    for a in (ax, bx):
        a.grid(axis="y", color="#e4e3dc", lw=0.6)
        for side in ("top", "right"):
            a.spines[side].set_visible(False)
    fig.tight_layout()
    out = ROOT / "paper/figs/kbs_rev18_reliability"
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
