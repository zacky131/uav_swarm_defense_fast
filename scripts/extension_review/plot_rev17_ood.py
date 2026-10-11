"""Two-panel OOD figure for rev17: equal-budget (500k) and extended-budget (5M) policies.

Reads reports/extension_review/rev17/rev17_evidence.json (build_rev17_evidence.py).
Colors are fixed per relation budget across panels; marker shape is a secondary encoding.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "reports/extension_review/rev17/rev17_evidence.json"
OUT = ROOT / "paper/figs/kbs_rev17_ood"
LABELS = ("3D/8A", "5D/16A", "6D/24A", "8D/40A", "Dynamics", "Strategy", "Sector", "Obs. noise")
BUDGETS = {  # same budget-to-color mapping as the extended-budget figure (build_rev16_evidence.py)
    "k1": ("$k=1$", "#1769aa", "o"),
    "k2": ("$k=2$", "#238b45", "s"),
    "k4": ("$k=4$", "#e67e22", "^"),
    "all": ("All-valid", "#c0392b", "D"),
}
INK, MUTED, GRID, REF = "#1f1f1e", "#5f5e58", "#e4e3dc", "#8a8983"


def clipped(means, sds):
    """Asymmetric SD whiskers clipped to the [0, 1] metric range."""
    m, sd = np.asarray(means, float), np.asarray(sds, float)
    return np.vstack([np.minimum(sd, m), np.minimum(sd, 1 - m)])


def main() -> int:
    ev = json.loads(EVIDENCE.read_text())
    configs = list(ev["ood_500k_archived"])
    mpl.rcParams.update({"font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED, "pdf.fonttype": 42})
    fig, axes = plt.subplots(1, 2, figsize=(7.1, 2.75), sharey=True,
                             gridspec_kw={"width_ratios": [1, 1.35]})
    x = np.arange(len(configs))
    heur = [ev["heuristics"].get(f"ood_{c}", {}).get("hungarian_lead", {}).get("mean_interception_rate")
            for c in configs]

    def reference(ax):
        for xi, value in zip(x, heur, strict=True):
            if value is not None:
                ax.hlines(value, xi - 0.42, xi + 0.42, color=REF, lw=1.5, zorder=1)

    ax = axes[0]
    reference(ax)
    for offset, key in ((-0.14, "k1"), (0.14, "k2")):
        label, color, marker = BUDGETS[key]
        means = [ev["ood_500k_archived"][c][f"{key}_mean"] for c in configs]
        sds = [ev["ood_500k_archived"][c][f"{key}_sd"] for c in configs]
        ax.errorbar(x + offset, means, yerr=clipped(means, sds), fmt=marker, ms=4.5, color=color, ecolor=color,
                    elinewidth=1, capsize=0, mec="white", mew=0.6, zorder=3, label=label)
    ax.set_title("(a) Equal budget: 500k fixed-team transitions", fontsize=8, color=INK, loc="left")

    ax = axes[1]
    reference(ax)
    offsets = dict(zip(BUDGETS, (-0.27, -0.09, 0.09, 0.27), strict=True))
    for key, (label, color, marker) in BUDGETS.items():
        means, sds = [], []
        for xi, c in zip(x, configs, strict=True):
            block = ev["ood_5m_selected"][c][key]
            if not block.get("complete"):
                means.append(np.nan)
                sds.append(np.nan)
                continue
            seeds = block["mean_interception_rate"]["seeds"]
            ax.scatter(np.full(5, xi + offsets[key]), seeds, s=8, color=color, alpha=0.5,
                       linewidths=0, zorder=2)
            means.append(np.mean(seeds))
            sds.append(np.std(seeds, ddof=1))
        ax.errorbar(x + offsets[key], means, yerr=clipped(means, sds), fmt=marker, ms=4.5, color=color,
                    ecolor=color, elinewidth=1, capsize=0, mec="white", mew=0.6, zorder=3, label=label)
    ax.set_title("(b) Extended budget: 5M fixed-team transitions", fontsize=8, color=INK, loc="left")

    for ax in axes:
        ax.set_xticks(x, LABELS, rotation=35, ha="right")
        ax.set_ylim(0, 1.02)
        ax.set_xlim(-0.6, len(configs) - 0.4)
        ax.grid(axis="y", color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("Interception rate")
    handles, labels = axes[1].get_legend_handles_labels()
    handles.append(mpl.lines.Line2D([], [], color=REF, lw=1.5))
    labels.append("Scripted Hungarian lead (privileged)")
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 1.04), labelcolor=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    for ext in ("pdf", "png"):
        fig.savefig(OUT.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
