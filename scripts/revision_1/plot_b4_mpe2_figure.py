"""Generate publication-grade 350-dpi Fig. 7 for converged 2M-step MPE2 simple_spread (N=6),
including No-op, Random, and Scripted Hungarian reference baselines."""

from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt


def main() -> int:
    root = Path(__file__).resolve().parents[2]
    rev1 = root / "paper/02_revision_1"
    d = json.loads((root / "results/revision_1/workstream_b/mpe2_simple_spread/mpe2_simple_spread_summary.json").read_text())
    by = d["by_condition"]
    refs = d["reference_baselines"]

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.3,
        "axes.titlesize": 10.2,
        "axes.labelsize": 9.3,
        "legend.fontsize": 8.0,
        "axes.spines.top": False,
        "axes.spines.right": False,
    })

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.05), gridspec_kw={"width_ratios": [1.22, 1.0]})

    order = [
        ("max_all",   r"All-valid (max)",     "#9467bd", "-",  "D"),
        ("mean_k1",   r"$k=1$ (mean)",        "#1f77b4", "-",  "o"),
        ("mean_k2",   r"$k=2$ (mean)",        "#2ca02c", "--", "s"),
        ("mean_all",  r"All-valid (mean)",    "#d62728", "-.", "^"),
        ("random_k1", r"Random $k=1$ (mean)", "#7f7f7f", ":",  "x"),
    ]

    # Reference horizontal lines in both panels
    ref_styles = [
        ("hungarian", f"Hungarian ({refs['hungarian']['mean_return']:.1f})", "#0f766e", "--"),
        ("noop",      f"No-op ({refs['noop']['mean_return']:.1f})",          "#475569", ":"),
        ("random",    f"Random ({refs['random']['mean_return']:.1f})",       "#94a3b8", "-."),
    ]
    for rkey, rlbl, rcol, rls in ref_styles:
        rv = refs[rkey]["mean_return"]
        ax1.axhline(rv, color=rcol, linestyle=rls, linewidth=1.25, alpha=0.85, zorder=1)
        ax2.axhline(rv, color=rcol, linestyle=rls, linewidth=1.25, alpha=0.85, zorder=1)

    # Direct clean labels on Panel (a) right margin for reference lines
    lbl_box = dict(facecolor="white", alpha=0.84, edgecolor="none", pad=0.8)
    ax1.text(2.02, refs["hungarian"]["mean_return"] - 0.85, f"Hungarian ({refs['hungarian']['mean_return']:.1f})",
             ha="right", va="top", fontsize=7.8, color="#0f766e", fontweight="bold", bbox=lbl_box, zorder=5)
    ax1.text(2.02, refs["noop"]["mean_return"] + 0.45, f"No-op ({refs['noop']['mean_return']:.1f})",
             ha="right", va="bottom", fontsize=7.8, color="#475569", bbox=lbl_box, zorder=5)
    ax1.text(2.02, refs["random"]["mean_return"] + 0.35, f"Random ({refs['random']['mean_return']:.1f})",
             ha="right", va="bottom", fontsize=7.8, color="#64748b", bbox=lbl_box, zorder=5)

    # Panel (a): Validation return curves (10 seeds mean +- 1 SD)
    for key, lbl, col, ls, mk in order:
        steps = np.array(by[key]["curve_steps"]) / 1e6
        mu = np.array(by[key]["curve_return_mean"])
        sd = np.array(by[key]["curve_return_sd"])
        ax1.plot(steps, mu, label=lbl, color=col, linestyle=ls, linewidth=2.0, marker=mk, markersize=4.2, zorder=3)
        ax1.fill_between(steps, mu - sd, mu + sd, color=col, alpha=0.14, zorder=2)

    ax1.set_title("(a) Validation return curves (10 seeds, 2M steps)", fontweight="bold")
    ax1.set_xlabel("Environment transitions (millions)")
    ax1.set_ylabel("MPE2 episode return (mean ± 1 SD)")
    ax1.set_xlim(0.12, 2.06)
    ax1.set_ylim(-44.0, -8.5)
    ax1.grid(True, linestyle=":", alpha=0.4)
    ax1.legend(loc="upper left", bbox_to_anchor=(0.01, 0.90), ncol=2, frameon=True, framealpha=0.92, edgecolor="#cccccc")

    # Panel (b): Per-seed held-out return on 200 disjoint MPE2 episodes
    rng = np.random.default_rng(42)
    short_labels = ["All\nmax", r"$k=1$" + "\nmean", r"$k=2$" + "\nmean", "All\nmean", "Rand\n" + r"$k=1$"]
    for idx, (key, lbl, col, ls, mk) in enumerate(order):
        vals = np.array(by[key]["per_seed_return"])
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        ax2.scatter(np.full_like(vals, idx, dtype=float) + jitter, vals, color=col, alpha=0.75, s=30, edgecolors="white", linewidths=0.4, zorder=3)
        mu = vals.mean()
        sd = vals.std(ddof=1)
        ax2.errorbar(idx, mu, yerr=sd, fmt="_", color="#111111", markersize=14, markeredgewidth=2.0, elinewidth=1.5, capsize=4, zorder=4)
        ax2.text(idx, vals.max() + 0.85, f"{mu:.1f}", ha="center", va="bottom", fontsize=8.4, fontweight="bold", color="#222222")

    ax2.set_xticks(range(len(order)))
    ax2.set_xticklabels(short_labels)
    ax2.set_title("(b) Held-out MPE2 return per seed (200 episodes)", fontweight="bold")
    ax2.set_ylabel("Mean episode return (higher is better)")
    ax2.set_ylim(-44.5, -8.5)
    ax2.grid(True, axis="y", linestyle=":", alpha=0.4)

    plt.tight_layout(w_pad=2.0)
    out_ms = rev1 / "02_manuscript/figs/fig7_mpe2_benchmark_R1.png"
    out_res = root / "results/revision_1/workstream_b/mpe2_simple_spread/fig7_mpe2_benchmark_R1.png"
    fig.savefig(out_ms, dpi=350, bbox_inches="tight")
    fig.savefig(out_res, dpi=350, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved 350-dpi figure to {out_ms}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
