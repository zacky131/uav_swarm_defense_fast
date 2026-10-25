"""Graphical abstract (rev19): knowledge prior + per-type relation budget, and the reliability result."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[2]
COLORS = {"k1": "#1769aa", "k2": "#238b45", "k4": "#e67e22", "all": "#c0392b"}
INK, MUTED = "#2b2a26", "#6b6a63"


def box(ax, x, y, w, h, title, body, color):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02", fc=color, ec="none", alpha=0.13))
    ax.text(x + w / 2, y + h - 0.06, title, ha="center", va="top", fontsize=9.5, weight="bold", color=INK)
    ax.text(x + w / 2, y + h - 0.2, body, ha="center", va="top", fontsize=7.6, color=INK, linespacing=1.35)


def main() -> int:
    a = json.loads((ROOT / "reports/extension_review/rev18/rev18_analysis.json").read_text())
    c, cost = a["conditions"], a["cost_to_working_policy_T090"]
    mpl.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(13.3, 5.0))
    ax = fig.add_axes([0.01, 0.04, 0.58, 0.9])
    ax.set_xlim(-0.01, 1.0)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.text(0.0, 0.98, "DRG-MARL: which relations, and how many?", fontsize=12, weight="bold", color=INK, va="top")
    specs = [
        (0.015, "Ego observation", "teammates (DD) and\nattackers (AD)\nwith masks", "#5f5e58"),
        (0.265, "Knowledge prior", "time to contact\nintercept time\nthreat-evaluation\ndoctrine rules", "#1769aa"),
        (0.515, "Relation budget k", "keep the top k\nper relation type\nk = 1, 2, 4, all", "#e67e22"),
        (0.765, "Graph actor", "fixed architecture\nand size; MAPPO\nwith CTDE", "#238b45"),
    ]
    for x, t, b, col in specs:
        box(ax, x, 0.42, 0.215, 0.42, t, b, col)
    for x in (0.235, 0.485, 0.735):
        ax.add_patch(FancyArrowPatch((x, 0.63), (x + 0.025, 0.63), arrowstyle="-|>", mutation_scale=12, color=MUTED))
    ax.text(0.0, 0.3, "Findings (tested UAV-defense task, 20 training seeds)", fontsize=9.5, weight="bold", color=INK)
    ax.text(0.0, 0.24,
            "- With mean aggregation, k = 1 trains reliably; k = 4 and all-valid fail in about half\n"
            "- Maximum aggregation narrows the gap and nearly closes it at 8 defenders, 40 attackers\n"
            "- A small budget helps only with a reachability prior; threat urgency alone fails",
            fontsize=8.3, color=INK, va="top", linespacing=1.6)
    bx = fig.add_axes([0.66, 0.2, 0.32, 0.62])
    keys = [("k1", "$k=1$"), ("k2", "$k=2$"), ("k4", "$k=4$"), ("all", "All-valid")]
    rates = [c[f"5M_mean_{b}"]["success_rate"] for b, _ in keys]
    bars = bx.bar(range(4), rates, color=[COLORS[b] for b, _ in keys], width=0.62)
    for i, (b, _) in enumerate(keys):
        cc = c[f"5M_mean_{b}"]
        bx.text(i, rates[i] + 0.03, f"{cc['successes']}/{cc['n']}", ha="center", fontsize=8.5, color=INK)
        bx.text(i, 0.04, f"{cost[b]['expected_M_per_working_policy']:.1f}M", ha="center", fontsize=8, color="white", weight="bold")
    bx.set_xticks(range(4))
    bx.set_xticklabels([lab for _, lab in keys], fontsize=9)
    bx.set_ylim(0, 1.15)
    bx.set_ylabel("Runs yielding a working policy", fontsize=8.5)
    bx.set_title("5M regime, mean aggregation: reliability and\ntransitions per working policy (inside bars)", fontsize=9, color=INK)
    for side in ("top", "right"):
        bx.spines[side].set_visible(False)
    del bars
    out = ROOT / "paper/figs/kbs_rev19_graphical_abstract"
    for ext in ("pdf", "png"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=300, bbox_inches="tight")
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
