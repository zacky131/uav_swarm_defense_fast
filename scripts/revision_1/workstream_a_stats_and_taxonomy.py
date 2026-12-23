"""Workstream A (Part 1): Statistical, Failure-Taxonomy, Feasibility, Wall-Clock,
and Early-Optimization Diagnostics for Revision 1 (KNOSYS-D-26-25951).

Zero new RL training: reads only frozen evaluation JSONs, training CSV logs,
and recorded wall-clock logs. Outputs verified JSON tables and 350-dpi PNG figures.

Covers:
  - R1-1 & R5-4: Newcombe-Wilson 95% CIs for success-rate differences + n=20 power justification
  - R1-2: Seed-cluster paired diff-in-diff (500k -> 5M sharing bridge parent) via seed-block bootstrap & GEE
  - R1-3: Retrospective validation-crossing audit & validation->sealed false-crossing rate
  - R1-4 & R5-5: Joint (interception, travel distance) distribution across all 314 policies & cutoff sensitivity
  - R1-6: Joint sealed-set performance (>=0.90) AND feasibility (collision<=0.02, boundary<=0.05) with 95% CIs
  - R2-1 & R3-1: Early-training PPO optimization dynamics (0-250k & 0-500k) comparing working vs collapsed seeds
  - R3-4 & R5-8: Wall-clock training durations per run & expected wall-clock hours per working policy
  - R5-1: Late-training (3M -> 5M) plateau slopes for working vs stationary vs active-incomplete seeds
"""

from __future__ import annotations

import csv
import json
import math
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
E17 = ROOT / "results/extension_review/rev17"
E18 = ROOT / "results/extension_review/rev18/eval/sealed"
E19 = ROOT / "results/extension_review/rev19/eval/sealed"
OUT = ROOT / "results/revision_1/workstream_a"
OUT.mkdir(parents=True, exist_ok=True)

SUCCESS_THRESH = 0.90
MAX_COLLISION_FRAC = 0.02
MAX_BOUNDARY_FRAC = 0.05


def agg(path: Path) -> dict:
    return json.loads((path / "aggregate_metrics.json").read_text())


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float, float]:
    lo = float(stats.beta.ppf(alpha / 2, k, n - k + 1)) if k > 0 else 0.0
    hi = float(stats.beta.ppf(1 - alpha / 2, k + 1, n - k)) if k < n else 1.0
    return lo, hi


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def newcombe_diff_ci(k1: int, n1: int, k2: int, n2: int, z: float = 1.959963984540054) -> dict:
    """Newcombe (1998) Method 10 hybrid Wilson score 95% CI for p1 - p2."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson_interval(k1, n1, z)
    l2, u2 = wilson_interval(k2, n2, z)
    diff = p1 - p2
    lo = diff - math.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2)
    hi = diff + math.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)
    return {
        "p1": p1,
        "p2": p2,
        "diff": diff,
        "newcombe_95": [max(-1.0, float(lo)), min(1.0, float(hi))],
        "fisher_two_sided_p": float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="two-sided")[1]),
        "fisher_one_sided_p": float(stats.fisher_exact([[k1, n1 - k1], [k2, n2 - k2]], alternative="greater")[1]),
    }


def get_central_paths() -> dict[str, list[tuple[int, str, Path]]]:
    """Return mapping condition -> list of (seed, run_name, sealed_eval_dir)."""
    old500 = {"k1": "kbs_topk_k1_final", "k4": "kbs_topk_k4_final", "all": "kbs_topk_all_valid_final"}
    out: dict[str, list[tuple[int, str, Path]]] = {}
    for b in ("k1", "k4", "all"):
        rows_500 = []
        rows_5m = []
        for s in range(20):
            if s < 5:
                r500 = f"{old500[b]}_seed{s}"
                p500 = E18 / r500
                r5m = f"ext_long_{b}_5m_seed{s}"
                p5m = E17 / "sealed5m" / f"{b}_seed{s}"
            else:
                r500 = f"rev18_mean_{b}_500k_seed{s}"
                p500 = E18 / r500
                r5m = f"rev18_mean_{b}_5m_seed{s}"
                p5m = E18 / r5m
            rows_500.append((s, r500, p500))
            rows_5m.append((s, r5m, p5m))
        out[f"500k_mean_{b}"] = rows_500
        out[f"5M_mean_{b}"] = rows_5m
    out["5M_mean_k2"] = [(s, f"ext_long_k2_5m_seed{s}", E17 / "sealed5m" / f"k2_seed{s}") for s in range(5)]
    for b in ("k4", "all"):
        rows_max = []
        for s in range(20):
            if s < 5:
                rm = f"rev17_agg_max_{b}_final_seed{s}"
                pm = E17 / "trained/sealed" / rm
            else:
                rm = f"rev18_agg_max_{b}_final_seed{s}"
                pm = E18 / rm
            rows_max.append((s, rm, pm))
        out[f"500k_max_{b}"] = rows_max
    return out


# ==============================================================================
# 1. R1-1 & R5-4: Success-rate difference CIs & n=20 power justification
# ==============================================================================
def analyze_r1_1_and_r5_4(central: dict) -> dict:
    counts = {}
    for k, items in central.items():
        vals = [agg(p)["mean_interception_rate"] for _, _, p in items]
        succ = sum(v >= SUCCESS_THRESH for v in vals)
        n = len(vals)
        counts[k] = {
            "successes": succ,
            "n": n,
            "rate": succ / n,
            "cp95": list(clopper_pearson(succ, n)),
            "wilson95": list(wilson_interval(succ, n)),
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)),
        }

    diffs = {
        "5M: k1 - k2": newcombe_diff_ci(counts["5M_mean_k1"]["successes"], 20, counts["5M_mean_k2"]["successes"], 5),
        "5M: k1 - k4": newcombe_diff_ci(counts["5M_mean_k1"]["successes"], 20, counts["5M_mean_k4"]["successes"], 20),
        "5M: k1 - all": newcombe_diff_ci(counts["5M_mean_k1"]["successes"], 20, counts["5M_mean_all"]["successes"], 20),
        "500k: k1 - k4": newcombe_diff_ci(counts["500k_mean_k1"]["successes"], 20, counts["500k_mean_k4"]["successes"], 20),
        "500k: k1 - all": newcombe_diff_ci(counts["500k_mean_k1"]["successes"], 20, counts["500k_mean_all"]["successes"], 20),
        "500k: k1 - max_k4": newcombe_diff_ci(counts["500k_mean_k1"]["successes"], 20, counts["500k_max_k4"]["successes"], 20),
        "500k: k1 - max_all": newcombe_diff_ci(counts["500k_mean_k1"]["successes"], 20, counts["500k_max_all"]["successes"], 20),
        "500k: max_k4 - mean_k4": newcombe_diff_ci(counts["500k_max_k4"]["successes"], 20, counts["500k_mean_k4"]["successes"], 20),
        "500k: max_all - mean_all": newcombe_diff_ci(counts["500k_max_all"]["successes"], 20, counts["500k_mean_all"]["successes"], 20),
    }

    # Exact one-sided Fisher power for n=5 vs n=20 (p1=0.95 vs p2 in {0.50, 0.55, 0.60})
    def exact_fisher_power(n: int, p1: float, p2: float, alpha: float = 0.05) -> float:
        power = 0.0
        for k1 in range(n + 1):
            prob1 = stats.binom.pmf(k1, n, p1)
            for k2 in range(n + 1):
                prob2 = stats.binom.pmf(k2, n, p2)
                if prob1 * prob2 < 1e-12:
                    continue
                pval = stats.fisher_exact([[k1, n - k1], [k2, n - k2]], alternative="greater")[1]
                if pval <= alpha:
                    power += prob1 * prob2
        return float(power)

    power_table = {
        f"n={n}_p1=0.95_vs_p2={p2}": exact_fisher_power(n, 0.95, p2)
        for n in (5, 20)
        for p2 in (0.50, 0.55, 0.60)
    }
    precision_all_pass = {
        "n=5_all_pass_cp95": list(clopper_pearson(5, 5)),
        "n=20_all_pass_cp95": list(clopper_pearson(20, 20)),
    }
    return {"counts": counts, "rate_differences": diffs, "power_justification": power_table, "precision": precision_all_pass}


# ==============================================================================
# 2. R1-2: Paired seed-cluster diff-in-diff accounting for shared bridge parent
# ==============================================================================
def analyze_r1_2_paired_narrowing(central: dict) -> dict:
    """Account for shared bridge initialization between 500k and 5M within each (budget, seed).

    Note: k1, k4, all each have their OWN independent bridge parents per seed index,
    while within each (budget, seed), the 500k and 5M runs share the exact same bridge parent.
    Therefore, the cluster unit is the bridge parent c = (budget, seed), with 2 paired outcomes
    (y_500k, y_5M). We resample the 20 independent bridge-parent clusters within each budget!
    """
    rng = np.random.default_rng(20261216)
    B = 20000

    # Extract paired arrays shape (20, 2): col 0 = 500k, col 1 = 5M
    inter_pair = {}
    succ_pair = {}
    for b in ("k1", "k4", "all"):
        v500 = np.array([agg(p)["mean_interception_rate"] for _, _, p in central[f"500k_mean_{b}"]])
        v5m = np.array([agg(p)["mean_interception_rate"] for _, _, p in central[f"5M_mean_{b}"]])
        inter_pair[b] = np.stack([v500, v5m], axis=1)
        succ_pair[b] = (inter_pair[b] >= SUCCESS_THRESH).astype(float)

    results = {}
    for label, other_budgets in [("k4", ["k4"]), ("all", ["all"]), ("pooled_large", ["k4", "all"])]:
        s_k1 = succ_pair["k1"]  # (20, 2)
        i_k1 = inter_pair["k1"]
        s_lg = np.vstack([succ_pair[b] for b in other_budgets])  # (20 or 40, 2)
        i_lg = np.vstack([inter_pair[b] for b in other_budgets])

        # Point estimates
        gap_s_500 = float(s_k1[:, 0].mean() - s_lg[:, 0].mean())
        gap_s_5m = float(s_k1[:, 1].mean() - s_lg[:, 1].mean())
        narrow_s = gap_s_500 - gap_s_5m  # positive => gap narrowed with longer training

        gap_i_500 = float(i_k1[:, 0].mean() - i_lg[:, 0].mean())
        gap_i_5m = float(i_k1[:, 1].mean() - i_lg[:, 1].mean())
        narrow_i = gap_i_500 - gap_i_5m

        # Exact paired within-cluster gain: g_c = y_5M - y_500k
        gain_s_k1 = s_k1[:, 1] - s_k1[:, 0]
        gain_s_lg = s_lg[:, 1] - s_lg[:, 0]
        # Notice: narrow_s == gain_s_lg.mean() - gain_s_k1.mean()!
        # Cluster-bootstrap resampling whole bridge-parent pairs (preserving 500k-5M correlation)
        idx_k1 = rng.integers(0, len(s_k1), size=(B, len(s_k1)))
        idx_lg = rng.integers(0, len(s_lg), size=(B, len(s_lg)))

        b_gap_s_500 = s_k1[idx_k1, 0].mean(axis=1) - s_lg[idx_lg, 0].mean(axis=1)
        b_gap_s_5m = s_k1[idx_k1, 1].mean(axis=1) - s_lg[idx_lg, 1].mean(axis=1)
        b_narrow_s = b_gap_s_500 - b_gap_s_5m

        b_gap_i_500 = i_k1[idx_k1, 0].mean(axis=1) - i_lg[idx_lg, 0].mean(axis=1)
        b_gap_i_5m = i_k1[idx_k1, 1].mean(axis=1) - i_lg[idx_lg, 1].mean(axis=1)
        b_narrow_i = b_gap_i_500 - b_gap_i_5m

        # Also exact Welch / cluster-SE on the within-parent paired change g_c = y_5M - y_500k
        se_narrow_s = math.sqrt(float(np.var(gain_s_k1, ddof=1)) / len(gain_s_k1) + float(np.var(gain_s_lg, ddof=1)) / len(gain_s_lg))
        z_s = narrow_s / se_narrow_s if se_narrow_s > 0 else float("inf")
        p_wald_s = float(2 * stats.norm.sf(abs(z_s)))

        gain_i_k1 = i_k1[:, 1] - i_k1[:, 0]
        gain_i_lg = i_lg[:, 1] - i_lg[:, 0]
        se_narrow_i = math.sqrt(float(np.var(gain_i_k1, ddof=1)) / len(gain_i_k1) + float(np.var(gain_i_lg, ddof=1)) / len(gain_i_lg))
        t_stat_i, p_welch_i = stats.ttest_ind(gain_i_lg, gain_i_k1, equal_var=False)

        # Within-parent correlation between 500k and 5M interception
        corr_k1 = float(np.corrcoef(i_k1[:, 0], i_k1[:, 1])[0, 1])
        corr_lg = float(np.corrcoef(i_lg[:, 0], i_lg[:, 1])[0, 1])

        results[label] = {
            "n_clusters_k1": len(s_k1),
            "n_clusters_other": len(s_lg),
            "success_rate": {
                "gap_500k": gap_s_500,
                "gap_500k_boot95": [float(np.percentile(b_gap_s_500, 2.5)), float(np.percentile(b_gap_s_500, 97.5))],
                "gap_5M": gap_s_5m,
                "gap_5M_boot95": [float(np.percentile(b_gap_s_5m, 2.5)), float(np.percentile(b_gap_s_5m, 97.5))],
                "narrowing_500k_minus_5M": narrow_s,
                "narrowing_cluster_boot95": [float(np.percentile(b_narrow_s, 2.5)), float(np.percentile(b_narrow_s, 97.5))],
                "cluster_se": se_narrow_s,
                "cluster_wald_z": z_s,
                "cluster_wald_two_sided_p": p_wald_s,
                "k1_paired_gain_500k_to_5M": float(gain_s_k1.mean()),
                "other_paired_gain_500k_to_5M": float(gain_s_lg.mean()),
            },
            "mean_interception": {
                "gap_500k": gap_i_500,
                "gap_5M": gap_i_5m,
                "narrowing_500k_minus_5M": narrow_i,
                "narrowing_cluster_boot95": [float(np.percentile(b_narrow_i, 2.5)), float(np.percentile(b_narrow_i, 97.5))],
                "cluster_se": se_narrow_i,
                "welch_t": float(t_stat_i),
                "welch_two_sided_p": float(p_welch_i),
                "within_parent_corr_k1": corr_k1,
                "within_parent_corr_other": corr_lg,
            },
        }
    return results


# ==============================================================================
# 3. R1-3: Retrospective validation-crossing audit & false-crossing rate
# ==============================================================================
def analyze_r1_3_retrospective_crossings(central: dict) -> dict:
    out = {}
    for cond in ("5M_mean_k1", "5M_mean_k2", "5M_mean_k4", "5M_mean_all", "500k_mean_k1", "500k_mean_k4", "500k_mean_all"):
        budget_M = 5.0 if cond.startswith("5M") else 0.5
        seed_rows = []
        for s, run_name, eval_dir in central[cond]:
            sealed_val = agg(eval_dir)["mean_interception_rate"]
            sealed_pass = sealed_val >= SUCCESS_THRESH
            eval_csv = ROOT / "runs" / run_name / "evaluation_metrics.csv"
            rows = sorted(csv.DictReader(open(eval_csv)), key=lambda r: int(r["global_step"]))
            first_cross_any = next((int(r["global_step"]) / 1e6 for r in rows if float(r["mean_interception_rate"]) >= SUCCESS_THRESH), None)
            first_cross_feas = next(
                (int(r["global_step"]) / 1e6 for r in rows if float(r["mean_interception_rate"]) >= SUCCESS_THRESH and float(r.get("selection_feasible", 1.0)) >= 0.5),
                None,
            )
            max_val = max(float(r["mean_interception_rate"]) for r in rows)
            seed_rows.append({
                "seed": s,
                "run": run_name,
                "sealed_interception": sealed_val,
                "sealed_pass": sealed_pass,
                "max_val_interception": max_val,
                "first_val_cross_090_M": first_cross_any,
                "first_val_cross_090_feasible_M": first_cross_feas,
                "crossed_val_090": first_cross_any is not None,
                "false_crossing": (first_cross_any is not None) and (not sealed_pass),
            })

        n = len(seed_rows)
        n_crossed = sum(r["crossed_val_090"] for r in seed_rows)
        n_false = sum(r["false_crossing"] for r in seed_rows)
        n_sealed_pass = sum(r["sealed_pass"] for r in seed_rows)
        n_sealed_pass_no_cross = sum((r["sealed_pass"] and not r["crossed_val_090"]) for r in seed_rows)

        # Retrospective expected cost (as in Table 3): working runs counted to first_val_cross_090_M, failed runs at full budget_M
        working_t = [r["first_val_cross_090_M"] for r in seed_rows if r["sealed_pass"] and r["first_val_cross_090_M"] is not None]
        if n_sealed_pass > 0 and len(working_t) == n_sealed_pass:
            total_retro = sum(working_t) + (n - n_sealed_pass) * budget_M
            retro_expected_cost = total_retro / n_sealed_pass
            median_t = float(np.median(working_t))
        else:
            retro_expected_cost = None
            median_t = None

        # Prospective stopping-rule cost if you stopped at first val>=0.90 crossing:
        # Each crossed run pays first_val_cross_090_M (even if it fails sealed test!), uncrossed runs pay budget_M;
        # divided by number of runs that crossed AND actually passed sealed test.
        n_true_pos = sum((r["crossed_val_090"] and r["sealed_pass"]) for r in seed_rows)
        if n_true_pos > 0:
            total_prosp = sum((r["first_val_cross_090_M"] if r["crossed_val_090"] else budget_M) for r in seed_rows)
            prosp_expected_cost = total_prosp / n_true_pos
        else:
            prosp_expected_cost = None

        out[cond] = {
            "n": n,
            "sealed_pass": n_sealed_pass,
            "crossed_val_090": n_crossed,
            "false_crossings_val_pass_sealed_fail": n_false,
            "false_crossing_rate_given_cross": (n_false / n_crossed) if n_crossed > 0 else 0.0,
            "sealed_pass_without_val_cross": n_sealed_pass_no_cross,
            "retrospective_median_time_to_090_M": median_t,
            "retrospective_expected_cost_M": retro_expected_cost,
            "prospective_first_crossing_expected_cost_M": prosp_expected_cost,
            "per_seed": seed_rows,
        }
    return out


# ==============================================================================
# 4. R1-6: Joint sealed-set performance AND feasibility criteria
# ==============================================================================
def analyze_r1_6_joint_feasibility(central: dict) -> dict:
    out = {}
    for cond, items in central.items():
        rows = []
        for s, run_name, eval_dir in items:
            m = agg(eval_dir)
            inter = m["mean_interception_rate"]
            coll = m["mean_collision_contact_fraction"]
            bnd = m["mean_boundary_contact_fraction"]
            perf_ok = inter >= SUCCESS_THRESH
            coll_ok = coll <= MAX_COLLISION_FRAC
            bnd_ok = bnd <= MAX_BOUNDARY_FRAC
            feas_ok = coll_ok and bnd_ok
            joint_ok = perf_ok and feas_ok
            rows.append({
                "seed": s,
                "interception": inter,
                "collision_frac": coll,
                "boundary_frac": bnd,
                "perf_ok": perf_ok,
                "coll_ok": coll_ok,
                "bnd_ok": bnd_ok,
                "feas_ok": feas_ok,
                "joint_ok": joint_ok,
            })
        n = len(rows)
        n_perf = sum(r["perf_ok"] for r in rows)
        n_feas = sum(r["feas_ok"] for r in rows)
        n_joint = sum(r["joint_ok"] for r in rows)
        n_coll_fail = sum(not r["coll_ok"] for r in rows)
        n_bnd_fail = sum(not r["bnd_ok"] for r in rows)
        out[cond] = {
            "n": n,
            "perf_pass": n_perf,
            "perf_cp95": list(clopper_pearson(n_perf, n)),
            "feas_pass": n_feas,
            "feas_cp95": list(clopper_pearson(n_feas, n)),
            "joint_pass": n_joint,
            "joint_rate": n_joint / n,
            "joint_cp95": list(clopper_pearson(n_joint, n)),
            "collision_failures": n_coll_fail,
            "boundary_failures": n_bnd_fail,
            "max_collision_frac": max(r["collision_frac"] for r in rows),
            "max_boundary_frac": max(r["boundary_frac"] for r in rows),
            "mean_collision_frac": float(np.mean([r["collision_frac"] for r in rows])),
            "mean_boundary_frac": float(np.mean([r["boundary_frac"] for r in rows])),
        }

    joint_diffs = {
        "5M joint: k1 - k2": newcombe_diff_ci(out["5M_mean_k1"]["joint_pass"], 20, out["5M_mean_k2"]["joint_pass"], 5),
        "5M joint: k1 - k4": newcombe_diff_ci(out["5M_mean_k1"]["joint_pass"], 20, out["5M_mean_k4"]["joint_pass"], 20),
        "5M joint: k1 - all": newcombe_diff_ci(out["5M_mean_k1"]["joint_pass"], 20, out["5M_mean_all"]["joint_pass"], 20),
        "500k joint: k1 - k4": newcombe_diff_ci(out["500k_mean_k1"]["joint_pass"], 20, out["500k_mean_k4"]["joint_pass"], 20),
        "500k joint: k1 - all": newcombe_diff_ci(out["500k_mean_k1"]["joint_pass"], 20, out["500k_mean_all"]["joint_pass"], 20),
        "500k joint: k1 - max_k4": newcombe_diff_ci(out["500k_mean_k1"]["joint_pass"], 20, out["500k_max_k4"]["joint_pass"], 20),
        "500k joint: k1 - max_all": newcombe_diff_ci(out["500k_mean_k1"]["joint_pass"], 20, out["500k_max_all"]["joint_pass"], 20),
    }
    return {"thresholds": {"interception": SUCCESS_THRESH, "max_collision_contact_fraction": MAX_COLLISION_FRAC, "max_boundary_contact_fraction": MAX_BOUNDARY_FRAC}, "conditions": out, "joint_differences": joint_diffs}


# ==============================================================================
# 5. R1-4 & R5-5: Joint (Interception, Distance) distribution & cutoff sensitivity
# ==============================================================================
def collect_all_314_policies(central: dict) -> list[dict]:
    """Reconstruct the exact 314-policy inventory from Supplementary Table tab:supp-314."""
    records = []

    def add_rec(group: str, cond: str, seed: int, path: Path):
        m = agg(path)
        records.append({
            "group": group,
            "condition": cond,
            "seed": seed,
            "interception": float(m["mean_interception_rate"]),
            "distance": float(m["mean_total_distance_traveled"]),
            "path": str(path.relative_to(ROOT)),
        })

    # 1. Central budgets: 165
    for cond, items in central.items():
        for s, _, p in items:
            add_rec("central_budgets", cond, s, p)

    # 2. Aggregation (35): sum k2,k4,all (15), max k2 (5), attention k2,k4,all (15)
    for b in ("k2", "k4", "all"):
        for s in range(5):
            add_rec("aggregation", f"sum_{b}", s, E17 / "trained/sealed" / f"rev17_agg_sum_{b}_final_seed{s}")
            add_rec("aggregation", f"att_{b}", s, E18 / f"rev18_agg_att_{b}_final_seed{s}")
    for s in range(5):
        add_rec("aggregation", "max_k2", s, E17 / "trained/sealed" / f"rev17_agg_max_k2_final_seed{s}")

    # 3. Knowledge priors (30): urgency, intercept, doctrine x k1, k2
    for pr in ("urgency", "intercept", "doctrine"):
        for b in ("k1", "k2"):
            for s in range(5):
                add_rec("priors", f"{pr}_{b}", s, E18 / f"rev18_prior_{pr}_{b}_final_seed{s}")

    # 4. Tuned k4 and all-valid, 500k and 5M (20)
    for b in ("k4", "all"):
        for s in range(5):
            add_rec("tuned", f"tuned_{b}_500k", s, E17 / "trained/sealed" / f"rev17_hp_{b}_lr1e4_ent003_500k_seed{s}")
            add_rec("tuned", f"tuned_{b}_5m", s, E17 / "trained5m/sealed" / f"hp_{b}_seed{s}")

    # 5. Persistent random k1 (5)
    for s in range(5):
        add_rec("persistent_random", "persistent_random_k1", s, E17 / "trained/sealed" / f"rev17_persist_k1_final_seed{s}")

    # 6. Strict-local k1 and k2 (10)
    for s in range(5):
        add_rec("strict_local", "strict_k1", s, E18 / f"kbs_strict_local_k1_final_seed{s}")
        add_rec("strict_local", "strict_k2", s, E18 / f"rev18_strict_k2_final_seed{s}")

    # 7. Bridge-free k1, k2, k4, all (20)
    for b in ("k1", "k2", "k4", "all"):
        for s in range(5):
            add_rec("bridge_free", f"nobridge_{b}", s, E18 / f"rev18_nobridge_{b}_700k_seed{s}")

    # 8. 5M baselines: Flat+M2, DeepSets, MAGAT, CASEC (20)
    for base in ("flat_m2", "deepsets", "magat", "casec"):
        for s in range(5):
            add_rec("baselines_5m", f"5m_{base}", s, E17 / "base5m/sealed" / f"{base}_seed{s}")

    # 9. 500k MAGAT, CASEC (default) and CASEC (tuned), seeds 0-2 (9)
    for s in range(3):
        add_rec("baselines_500k", "500k_magat", s, E18 / f"stage3_magat_inspired_final_seed{s}")
        add_rec("baselines_500k", "500k_casec", s, E18 / f"stage3_casec_inspired_final_seed{s}")
        add_rec("baselines_500k", "500k_casec_tuned", s, E18 / f"rev18_hp_casec_lr3e4_ent003_500k_seed{s}")

    return records


def analyze_r1_4_failure_taxonomy(central: dict) -> dict:
    all_314 = collect_all_314_policies(central)
    # Four larger-budget mean conditions (the 80 runs with 59 failures in Section 5.3)
    four_large_conds = {"500k_mean_k4", "500k_mean_all", "5M_mean_k4", "5M_mean_all"}
    four_large = [r for r in all_314 if r["condition"] in four_large_conds]
    four_large_failed = [r for r in four_large if r["interception"] < SUCCESS_THRESH]

    i_cuts = [0.20, 0.25, 0.30, 0.35, 0.40]
    d_cuts = [600, 700, 800, 900, 1000]

    grid_4large = {}
    grid_all314 = {}
    for ic in i_cuts:
        grid_4large[str(ic)] = {}
        grid_all314[str(ic)] = {}
        for dc in d_cuts:
            c4 = sum((r["interception"] < ic and r["distance"] < dc) for r in four_large_failed)
            c314 = sum((r["interception"] < ic and r["distance"] < dc) for r in all_314)
            grid_4large[str(ic)][str(dc)] = c4
            grid_all314[str(ic)][str(dc)] = c314

    # Quantify gap between stationary cluster and active cluster
    stat_4 = [r for r in four_large_failed if r["interception"] < 0.30 and r["distance"] < 800]
    act_4 = [r for r in four_large_failed if not (r["interception"] < 0.30 and r["distance"] < 800)]
    work_4 = [r for r in four_large if r["interception"] >= SUCCESS_THRESH]

    stat_314 = [r for r in all_314 if r["interception"] < 0.30 and r["distance"] < 800]
    act_fail_314 = [r for r in all_314 if r["interception"] < SUCCESS_THRESH and not (r["interception"] < 0.30 and r["distance"] < 800)]
    work_314 = [r for r in all_314 if r["interception"] >= SUCCESS_THRESH]

    # Plot publication-ready 350-dpi joint scatter figure
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.6, 4.3), dpi=350, sharey=True)
    plt.rcParams["font.family"] = "sans-serif"

    # Left panel: 4 central larger-budget conditions (n=80)
    for ax, dataset, title in [
        (ax1, four_large, "(a) Central larger-budget mean runs (n = 80)"),
        (ax2, all_314, "(b) All sealed-set learned policies (n = 314)"),
    ]:
        # Shaded cutoff sensitivity box
        ax.axvspan(600, 1000, ymin=0.0, ymax=0.40, color="#FEE2E2", alpha=0.28, zorder=0)
        ax.axhline(0.30, color="#DC2626", linestyle="--", linewidth=1.1, zorder=1)
        ax.axvline(800, color="#DC2626", linestyle="--", linewidth=1.1, zorder=1)
        ax.axhline(0.90, color="#059669", linestyle=":", linewidth=1.2, zorder=1)

        s_pts = [r for r in dataset if r["interception"] < 0.30 and r["distance"] < 800]
        a_pts = [r for r in dataset if r["interception"] < 0.90 and not (r["interception"] < 0.30 and r["distance"] < 800)]
        w_pts = [r for r in dataset if r["interception"] >= 0.90]

        ax.scatter([r["distance"] for r in s_pts], [r["interception"] for r in s_pts],
                   c="#DC2626", s=26, alpha=0.82, edgecolors="white", linewidth=0.4, label=f"Stationary collapse (n={len(s_pts)})", zorder=3)
        ax.scatter([r["distance"] for r in a_pts], [r["interception"] for r in a_pts],
                   c="#D97706", s=26, alpha=0.82, edgecolors="white", linewidth=0.4, label=f"Active incomplete (n={len(a_pts)})", zorder=3)
        ax.scatter([r["distance"] for r in w_pts], [r["interception"] for r in w_pts],
                   c="#0284C7", s=24, alpha=0.72, edgecolors="white", linewidth=0.4, label=f"Working >= 0.90 (n={len(w_pts)})", zorder=3)

        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.set_xlabel("Mean team distance traveled per episode (m)", fontsize=9.5)
        ax.set_xlim(0, 1450)
        ax.set_ylim(0.0, 1.04)
        ax.grid(True, linestyle="--", alpha=0.3)
        ax.legend(loc="lower right", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)
    ax1.set_ylabel("Sealed-set interception rate", fontsize=9.5)
    plt.tight_layout()
    fig_path = OUT / "fig_r1_failure_joint_distribution.png"
    fig.savefig(fig_path, dpi=350, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    return {
        "total_policies_reconstructed": len(all_314),
        "four_large_n": len(four_large),
        "four_large_failed_n": len(four_large_failed),
        "four_large_ranges": {
            "stationary_n": len(stat_4),
            "stationary_inter_range": [min(r["interception"] for r in stat_4), max(r["interception"] for r in stat_4)],
            "stationary_dist_range": [min(r["distance"] for r in stat_4), max(r["distance"] for r in stat_4)],
            "active_failed_n": len(act_4),
            "active_failed_inter_range": [min(r["interception"] for r in act_4), max(r["interception"] for r in act_4)],
            "active_failed_dist_range": [min(r["distance"] for r in act_4), max(r["distance"] for r in act_4)],
            "working_n": len(work_4),
            "working_dist_range": [min(r["distance"] for r in work_4), max(r["distance"] for r in work_4)],
            "distance_gap_stationary_to_active": min(r["distance"] for r in act_4) - max(r["distance"] for r in stat_4),
            "interception_gap_stationary_to_active": min(r["interception"] for r in act_4) - max(r["interception"] for r in stat_4),
        },
        "all_314_ranges": {
            "stationary_n": len(stat_314),
            "stationary_inter_range": [min(r["interception"] for r in stat_314), max(r["interception"] for r in stat_314)],
            "stationary_dist_range": [min(r["distance"] for r in stat_314), max(r["distance"] for r in stat_314)],
            "active_failed_n": len(act_fail_314),
            "active_failed_dist_range": [min(r["distance"] for r in act_fail_314), max(r["distance"] for r in act_fail_314)],
            "working_n": len(work_314),
            "working_dist_range": [min(r["distance"] for r in work_314), max(r["distance"] for r in work_314)],
            "below_030_total": sum(r["interception"] < 0.30 for r in all_314),
        },
        "sensitivity_grid_four_large_failed": grid_4large,
        "sensitivity_grid_all_314": grid_all314,
        "figure": str(fig_path.relative_to(ROOT)),
    }


# ==============================================================================
# 6. R2-1, R3-1, R5-1: Early PPO optimization dynamics & 3M->5M plateau analysis
# ==============================================================================
def analyze_r2_1_optimization_and_plateaus(central: dict) -> dict:
    # A. Early training diagnostics (0-200k transitions) across all 5M runs (seeds 0..19)
    # Compare: k1 (working), large-working (k4/all >= 0.90), large-active-incomplete, large-stationary
    groups_early = {"k1_working": [], "large_working": [], "large_active_fail": [], "large_stationary": []}
    traj_by_budget = {"k1": [], "k4": [], "all": []}
    plateaus = {"working": [], "active_incomplete": [], "stationary": []}

    metrics_cols = [
        "actor_gradient_norm", "actor_gradient_norm_std", "actor_gradient_clip_fraction",
        "clip_fraction", "value_loss", "explained_variance", "entropy", "mean_action_std",
        "return_standard_deviation", "approx_kl",
    ]

    for b in ("k1", "k4", "all"):
        for s, run_name, eval_dir in central[f"5M_mean_{b}"]:
            m = agg(eval_dir)
            inter = m["mean_interception_rate"]
            dist = m["mean_total_distance_traveled"]
            if b == "k1":
                gkey = "k1_working"
            elif inter >= SUCCESS_THRESH:
                gkey = "large_working"
            elif inter < 0.30 and dist < 800:
                gkey = "large_stationary"
            else:
                gkey = "large_active_fail"

            diag_csv = ROOT / "runs" / run_name / "training_diagnostics.csv"
            if diag_csv.exists():
                rows = list(csv.DictReader(open(diag_csv)))
                early = [r for r in rows if int(float(r["transition"])) <= 250000]
                mid = [r for r in rows if 250000 < int(float(r["transition"])) <= 1000000]
                late = [r for r in rows if int(float(r["transition"])) >= 4000000]
                rec = {"budget": b, "seed": s, "interception": inter}
                for phase_name, sub in [("early_0_250k", early), ("mid_250k_1M", mid), ("late_4M_5M", late)]:
                    if sub:
                        rec[phase_name] = {c: float(np.mean([float(r[c]) for r in sub if r.get(c, "") != ""])) for c in metrics_cols if c in sub[0]}
                groups_early[gkey].append(rec)

                # Bin into 25k chunks up to 500k for curve plot
                bins = {}
                for r in rows:
                    t = int(float(r["transition"]))
                    if t <= 500000:
                        bk = (t // 25000) * 25
                        bins.setdefault(bk, []).append({
                            "grad": float(r["actor_gradient_norm"]),
                            "clip": float(r["clip_fraction"]),
                            "ev": float(r["explained_variance"]),
                            "vloss": float(r["value_loss"]),
                            "ent": float(r["entropy"]),
                            "astd": float(r["mean_action_std"]),
                        })
                traj_by_budget[b].append((gkey, bins))

            # Late plateau check (3M -> 5M validation interception)
            ev_csv = ROOT / "runs" / run_name / "evaluation_metrics.csv"
            if ev_csv.exists():
                erows = sorted(csv.DictReader(open(ev_csv)), key=lambda r: int(r["global_step"]))
                at_3m = [float(r["mean_interception_rate"]) for r in erows if 2800000 <= int(r["global_step"]) <= 3200000]
                at_5m = [float(r["mean_interception_rate"]) for r in erows if int(r["global_step"]) >= 4600000]
                if at_3m and at_5m:
                    delta = float(np.mean(at_5m) - np.mean(at_3m))
                    pkey = "working" if inter >= SUCCESS_THRESH else ("stationary" if (inter < 0.30 and dist < 800) else "active_incomplete")
                    plateaus[pkey].append({
                        "budget": b, "seed": s, "val_3m": float(np.mean(at_3m)), "val_5m": float(np.mean(at_5m)),
                        "delta_3m_to_5m": delta, "sealed": inter,
                    })

    # Summarize early/mid/late diagnostics by group
    summary_groups = {}
    for gkey, items in groups_early.items():
        if not items:
            continue
        summary_groups[gkey] = {"n": len(items)}
        for phase in ("early_0_250k", "mid_250k_1M", "late_4M_5M"):
            phase_items = [it[phase] for it in items if phase in it]
            if phase_items:
                summary_groups[gkey][phase] = {
                    c: {"mean": float(np.mean([p[c] for p in phase_items])), "sd": float(np.std([p[c] for p in phase_items], ddof=1)) if len(phase_items) > 1 else 0.0}
                    for c in phase_items[0]
                }

    # Plot early optimization dynamics (0-500k) comparing k1 vs large_working vs large_active_fail vs large_stationary
    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), dpi=350)
    styles = [
        ("k1_working", "k=1 working", "#0284C7", "-"),
        ("large_working", "k=4 / all working", "#059669", "-"),
        ("large_active_fail", "k=4 / all active incomplete", "#D97706", "--"),
        ("large_stationary", "k=4 / all stationary collapse", "#DC2626", ":"),
    ]
    all_trajs = []
    for b in ("k1", "k4", "all"):
        all_trajs.extend(traj_by_budget[b])

    bks = sorted(set(bk for _, bins in all_trajs for bk in bins.keys()))
    for ax, metric, ylabel, title in [
        (axes[0], "ev", "Explained variance", "(a) Critic explained variance"),
        (axes[1], "vloss", "Value loss", "(b) Critic value loss"),
        (axes[2], "grad", "Pre-clip actor grad norm", "(c) Actor gradient norm"),
    ]:
        for gkey, label, col, ls in styles:
            g_runs = [bins for gk, bins in all_trajs if gk == gkey]
            if not g_runs:
                continue
            xs, ms, sds = [], [], []
            for bk in bks:
                vals = [float(np.mean([r[metric] for r in bins[bk]])) for bins in g_runs if bk in bins]
                if vals:
                    xs.append(bk)
                    ms.append(float(np.mean(vals)))
                    sds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            xs_a, ms_a, sds_a = np.array(xs), np.array(ms), np.array(sds)
            ax.plot(xs_a, ms_a, color=col, linestyle=ls, linewidth=1.8, label=f"{label} (n={len(g_runs)})")
            ax.fill_between(xs_a, ms_a - sds_a, ms_a + sds_a, color=col, alpha=0.12)
        ax.set_xlabel("Fixed-team transitions (k)", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.set_title(title, fontsize=10, fontweight="bold")
        ax.grid(True, linestyle="--", alpha=0.3)
    axes[0].legend(loc="lower right", fontsize=7.6, frameon=True, facecolor="white")
    plt.tight_layout()
    fig_path = OUT / "fig_r1_early_optimization_dynamics.png"
    fig.savefig(fig_path, dpi=350, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)

    plateau_summary = {}
    for pkey, plist in plateaus.items():
        if plist:
            ds = [x["delta_3m_to_5m"] for x in plist]
            plateau_summary[pkey] = {
                "n": len(plist),
                "mean_val_3m": float(np.mean([x["val_3m"] for x in plist])),
                "mean_val_5m": float(np.mean([x["val_5m"] for x in plist])),
                "mean_delta_3m_to_5m": float(np.mean(ds)),
                "median_delta_3m_to_5m": float(np.median(ds)),
                "max_delta_3m_to_5m": float(np.max(ds)),
            }

    return {
        "group_optimization_summary": summary_groups,
        "late_plateau_3M_to_5M": plateau_summary,
        "figure": str(fig_path.relative_to(ROOT)),
    }


# ==============================================================================
# 7. R3-4 & R5-8: Wall-clock training times from logs & run timestamps
# ==============================================================================
def analyze_r3_4_wall_clock(central: dict, r1_3: dict) -> dict:
    completed_log = ROOT / "results/extension_review/rev17_training_logs/_completed.txt"
    logged_secs = {}
    if completed_log.exists():
        for line in completed_log.read_text().splitlines():
            m = re.match(r"^\S+\s+(\S+)\s+rc=(\d+)\s+(\d+)s", line.strip())
            if m and int(m.group(2)) == 0:
                logged_secs[m.group(1)] = int(m.group(3))

    # Group logged wall-clock times by job family
    families = {
        "500k_mean_k1_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_k1_500k_seed")],
        "500k_mean_k4_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_k4_500k_seed")],
        "500k_mean_all_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_all_500k_seed")],
        "500k_max_k4_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_agg_max_k4_final_seed")],
        "500k_max_all_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_agg_max_all_final_seed")],
        "5M_mean_k1_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_k1_5m_seed")],
        "5M_mean_k4_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_k4_5m_seed")],
        "5M_mean_all_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_all_5m_seed")],
        "bridge_200k_k1_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_k1_bridge_seed")],
        "bridge_200k_k4_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_k4_bridge_seed")],
        "bridge_200k_all_rev18": [v for k, v in logged_secs.items() if k.startswith("rev18_mean_all_bridge_seed")],
        "scale_8v40_all_max_5M": [v for k, v in logged_secs.items() if k.startswith("rev19_scale8x40_all_max_seed")],
        "500k_att_k2": [v for k, v in logged_secs.items() if k.startswith("rev18_agg_att_k2_final_seed")],
        "500k_att_k4": [v for k, v in logged_secs.items() if k.startswith("rev18_agg_att_k4_final_seed")],
        "500k_att_all": [v for k, v in logged_secs.items() if k.startswith("rev18_agg_att_all_final_seed")],
        "5M_base_deepsets": [v for k, v in logged_secs.items() if k.startswith("rev17_base_deepsets_5m_seed")],
        "5M_base_magat": [v for k, v in logged_secs.items() if k.startswith("rev17_base_magat_5m_seed")],
        "5M_base_casec": [v for k, v in logged_secs.items() if k.startswith("rev17_base_casec_5m_seed")],
    }

    # Also compute wall-clock duration from file mtimes (manifest.json -> training_metrics.csv) for rev18 5M runs if not in _completed.txt
    for b in ("k1", "k4", "all"):
        key = f"5M_mean_{b}_mtime_fallback"
        durs = []
        for s, run_name, _ in central[f"5M_mean_{b}"]:
            rdir = ROOT / "runs" / run_name
            m1, m2 = rdir / "manifest.json", rdir / "training_metrics.csv"
            if m1.exists() and m2.exists():
                dt = m2.stat().st_mtime - m1.stat().st_mtime
                if 300 < dt < 200000:
                    durs.append(dt)
        families[key] = durs

    summary = {}
    for k, vals in families.items():
        if vals:
            summary[k] = {
                "n": len(vals),
                "mean_sec": float(np.mean(vals)),
                "sd_sec": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "median_sec": float(np.median(vals)),
                "mean_min": float(np.mean(vals) / 60.0),
                "mean_hr": float(np.mean(vals) / 3600.0),
            }

    # Compute expected wall-clock hours per working policy in 5M regime (combining per-M-transition wall time with retrospective expected cost)
    expected_wc = {}
    for b in ("k1", "k4", "all"):
        ref_key = f"5M_mean_{b}_rev18" if f"5M_mean_{b}_rev18" in summary else f"5M_mean_{b}_mtime_fallback"
        if ref_key in summary and r1_3[f"5M_mean_{b}"]["retrospective_expected_cost_M"] is not None:
            hr_per_5m = summary[ref_key]["mean_hr"]
            hr_per_1m = hr_per_5m / 5.0
            cost_M = r1_3[f"5M_mean_{b}"]["retrospective_expected_cost_M"]
            expected_wc[b] = {
                "source": ref_key,
                "mean_hr_per_5M_run": hr_per_5m,
                "retrospective_expected_cost_M": cost_M,
                "expected_wall_clock_hr_per_working_policy": hr_per_1m * cost_M,
                "expected_wall_clock_min_per_working_policy": hr_per_1m * cost_M * 60.0,
            }
    return {"logged_job_families": summary, "expected_wall_clock_5M": expected_wc}


def main() -> int:
    central = get_central_paths()
    r1_1 = analyze_r1_1_and_r5_4(central)
    r1_2 = analyze_r1_2_paired_narrowing(central)
    r1_3 = analyze_r1_3_retrospective_crossings(central)
    r1_6 = analyze_r1_6_joint_feasibility(central)
    r1_4 = analyze_r1_4_failure_taxonomy(central)
    r2_1 = analyze_r2_1_optimization_and_plateaus(central)
    r3_4 = analyze_r3_4_wall_clock(central, r1_3)

    report = {
        "R1_1_and_R5_4_rate_diffs_and_power": r1_1,
        "R1_2_paired_seed_cluster_narrowing": r1_2,
        "R1_3_retrospective_crossings": r1_3,
        "R1_4_and_R5_5_failure_taxonomy": r1_4,
        "R1_6_joint_performance_and_feasibility": r1_6,
        "R2_1_R3_1_R5_1_optimization_and_plateaus": r2_1,
        "R3_4_R5_8_wall_clock": r3_4,
    }
    out_json = OUT / "stats_and_taxonomy_summary.json"
    out_json.write_text(json.dumps(report, indent=2))

    # Print crisp terminal summary
    print("=== R1-1: Newcombe 95% CIs for success-rate differences ===")
    for k, v in r1_1["rate_differences"].items():
        print(f"  {k:24s}: diff={v['diff']:+.3f}, Newcombe 95%=[{v['newcombe_95'][0]:+.3f}, {v['newcombe_95'][1]:+.3f}], Fisher 1s p={v['fisher_one_sided_p']:.4g}")

    print("\n=== R5-4: Exact Fisher Power (p1=0.95) ===")
    for k, v in r1_1["power_justification"].items():
        print(f"  {k:24s}: power={v:.3f}")

    print("\n=== R1-2: Paired Seed-Cluster Narrowing (500k -> 5M, shared bridge parent) ===")
    for k, v in r1_2.items():
        sr = v["success_rate"]
        mi = v["mean_interception"]
        print(f"  {k:12s}: gap_500k={sr['gap_500k']:+.3f} -> gap_5M={sr['gap_5M']:+.3f}, narrowing={sr['narrowing_500k_minus_5M']:+.3f} "
              f"boot95=[{sr['narrowing_cluster_boot95'][0]:+.3f}, {sr['narrowing_cluster_boot95'][1]:+.3f}], Wald p={sr['cluster_wald_two_sided_p']:.4g}")
        print(f"                interception narrowing={mi['narrowing_500k_minus_5M']:+.3f} "
              f"boot95=[{mi['narrowing_cluster_boot95'][0]:+.3f}, {mi['narrowing_cluster_boot95'][1]:+.3f}], Welch p={mi['welch_two_sided_p']:.4g}")

    print("\n=== R1-3: Retrospective Val Crossings & False-Crossing Rate ===")
    for k, v in r1_3.items():
        print(f"  {k:12s}: crossed={v['crossed_val_090']}/{v['n']}, sealed_pass={v['sealed_pass']}/{v['n']}, "
              f"false_cross={v['false_crossings_val_pass_sealed_fail']}, retro_cost={v['retrospective_expected_cost_M']}, prosp_cost={v['prospective_first_crossing_expected_cost_M']}")

    print("\n=== R1-6: Joint Sealed-Set Performance (>=0.90) & Feasibility (coll<=0.02, bnd<=0.05) ===")
    for k, v in r1_6["conditions"].items():
        print(f"  {k:14s}: perf={v['perf_pass']}/{v['n']}, feas={v['feas_pass']}/{v['n']}, "
              f"JOINT={v['joint_pass']}/{v['n']} CP95=[{v['joint_cp95'][0]:.2f}, {v['joint_cp95'][1]:.2f}] "
              f"(coll_fail={v['collision_failures']}, bnd_fail={v['boundary_failures']})")

    print("\n=== R1-4 / R5-5: Failure Taxonomy & Cutoff Sensitivity ===")
    print(f"  Reconstructed {r1_4['total_policies_reconstructed']} policies; 4-large gap: dist={r1_4['four_large_ranges']['distance_gap_stationary_to_active']:.1f}m, inter={r1_4['four_large_ranges']['interception_gap_stationary_to_active']:.3f}")
    print("  Sensitivity (4-large failed, rows=interception, cols=distance 600..1000):")
    for ic, row in r1_4["sensitivity_grid_four_large_failed"].items():
        print(f"    I<{ic}: {row}")
    print("  Sensitivity (all 314, rows=interception, cols=distance 600..1000):")
    for ic, row in r1_4["sensitivity_grid_all_314"].items():
        print(f"    I<{ic}: {row}")

    print("\n=== R5-1: Late-training 3M -> 5M plateau ===")
    for k, v in r2_1["late_plateau_3M_to_5M"].items():
        print(f"  {k:18s}: n={v['n']}, val_3m={v['mean_val_3m']:.3f}, val_5m={v['mean_val_5m']:.3f}, mean_delta={v['mean_delta_3m_to_5m']:+.4f}, max_delta={v['max_delta_3m_to_5m']:+.4f}")

    print("\n=== R3-4 / R5-8: Wall-Clock Summary ===")
    for k, v in r3_4["expected_wall_clock_5M"].items():
        print(f"  5M {k:4s}: {v['mean_hr_per_5M_run']:.2f} hr/run -> expected {v['expected_wall_clock_hr_per_working_policy']:.2f} hr ({v['expected_wall_clock_min_per_working_policy']:.1f} min) per working policy")

    print(f"\nSaved full JSON to: {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
