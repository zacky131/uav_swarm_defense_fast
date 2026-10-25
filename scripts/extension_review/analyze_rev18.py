"""rev18 statistics: success rates, exact tests, pooled Firth logistic models, and cost to a
working policy. Reads evaluation outputs only; trains nothing.

Success criterion (predefined for every condition): sealed-set interception >= 0.90.
Stationary collapse: interception < 0.30 and mean distance travelled per episode < 800.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
E18 = ROOT / "results/extension_review/rev18/eval/sealed"
E17 = ROOT / "results/extension_review/rev17"
OUT = ROOT / "reports/extension_review/rev18"
SUCCESS = 0.90


def agg(path: Path) -> dict:
    return json.loads((path / "aggregate_metrics.json").read_text())


def condition(paths: list[Path]) -> dict:
    rows = [agg(p) for p in paths]
    inter = [r["mean_interception_rate"] for r in rows]
    dist = [r["mean_total_distance_traveled"] for r in rows]
    success = [x >= SUCCESS for x in inter]
    stationary = [i < 0.30 and d < 800 for i, d in zip(inter, dist, strict=True)]
    n, k = len(rows), int(sum(success))
    lo = stats.beta.ppf(0.025, k, n - k + 1) if k > 0 else 0.0
    hi = stats.beta.ppf(0.975, k + 1, n - k) if k < n else 1.0
    return {"n": n, "successes": k, "success_rate": k / n, "clopper_pearson_95": [float(lo), float(hi)],
            "stationary": int(sum(stationary)), "mean": float(np.mean(inter)), "sd": float(np.std(inter, ddof=1)),
            "seeds": inter, "distance": dist}


def runs(prefix: str, seeds) -> list[Path]:
    return [E18 / f"{prefix}_seed{s}" for s in seeds]


def crossing(run: str, threshold: float = 0.95) -> float | None:
    rows = sorted(csv.DictReader(open(ROOT / "runs" / run / "evaluation_metrics.csv")), key=lambda r: int(r["global_step"]))
    return next((int(r["global_step"]) / 1e6 for r in rows if float(r["mean_interception_rate"]) >= threshold), None)


def firth_logistic(x: np.ndarray, y: np.ndarray, iters: int = 200) -> dict:
    """Firth-penalized logistic regression with profile-likelihood-free Wald SEs and LR tests."""
    def fit(xm):
        beta = np.zeros(xm.shape[1])
        for _ in range(iters):
            p = 1 / (1 + np.exp(-xm @ beta))
            w = p * (1 - p)
            info = xm.T @ (xm * w[:, None])
            inv = np.linalg.inv(info)
            h = np.einsum("ij,jk,ik->i", xm * np.sqrt(w)[:, None], inv, xm * np.sqrt(w)[:, None])
            score = xm.T @ (y - p + h * (0.5 - p))
            step = inv @ score
            beta += step
            if np.max(np.abs(step)) < 1e-9:
                break
        p = 1 / (1 + np.exp(-xm @ beta))
        info = xm.T @ (xm * (p * (1 - p))[:, None])
        loglik = np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)) + 0.5 * np.linalg.slogdet(info)[1]
        return beta, np.sqrt(np.diag(np.linalg.inv(info))), loglik
    beta, se, ll = fit(x)
    lr_p = []
    for j in range(1, x.shape[1]):
        _, _, ll0 = fit(np.delete(x, j, axis=1))
        lr_p.append(float(stats.chi2.sf(2 * (ll - ll0), 1)))
    return {"coef": beta.tolist(), "se": se.tolist(), "lr_p_values": lr_p}


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res: dict = {"criterion": f"sealed interception >= {SUCCESS}"}
    old500 = {"k1": "kbs_topk_k1_final", "k4": "kbs_topk_k4_final", "all": "kbs_topk_all_valid_final"}
    c = {}
    for b in ("k1", "k4", "all"):
        c[f"500k_mean_{b}"] = condition(runs(old500[b], range(5)) + runs(f"rev18_mean_{b}_500k", range(5, 20)))
        c[f"5M_mean_{b}"] = condition([E17 / "sealed5m" / f"{b}_seed{s}" for s in range(5)] + runs(f"rev18_mean_{b}_5m", range(5, 20)))
    for b in ("k4", "all"):
        c[f"500k_max_{b}"] = condition([E17 / "trained/sealed" / f"rev17_agg_max_{b}_final_seed{s}" for s in range(5)]
                                       + runs(f"rev18_agg_max_{b}_final", range(5, 20)))
    c["5M_mean_k2"] = condition([E17 / "sealed5m" / f"k2_seed{s}" for s in range(5)])
    res["conditions"] = c
    tests = {}
    for regime in ("500k_mean", "5M_mean"):
        for b in ("k4", "all"):
            a, d = c[f"{regime}_k1"], c[f"{regime}_{b}"]
            table = [[a["successes"], a["n"] - a["successes"]], [d["successes"], d["n"] - d["successes"]]]
            tests[f"{regime}: k1 vs {b}"] = float(stats.fisher_exact(table, alternative="greater")[1])
    for b in ("k4", "all"):
        a, d = c["500k_mean_k1"], c[f"500k_max_{b}"]
        tests[f"500k: k1 vs max-aggregation {b}"] = float(stats.fisher_exact(
            [[a["successes"], a["n"] - a["successes"]], [d["successes"], d["n"] - d["successes"]]], alternative="greater")[1])
    res["fisher_one_sided"] = tests
    # pooled Firth model: failure ~ larger budget + 5M regime + max aggregation
    rows = []
    for key, cond in c.items():
        if key == "5M_mean_k2":
            continue
        large = 0 if key.endswith("k1") else 1
        five = 1 if key.startswith("5M") else 0
        mx = 1 if "_max_" in key else 0
        rows += [(1, large, five, mx, 1 - int(x >= SUCCESS)) for x in cond["seeds"]]
    arr = np.array(rows, float)
    res["pooled_firth_failure"] = {"terms": ["intercept", "larger_budget", "5M_regime", "max_aggregation"],
                                   **firth_logistic(arr[:, :4], arr[:, 4]), "n": len(rows)}
    # parents -> collapse (5M and 500k mean runs, 20 seeds each)
    pe = ROOT / "results/extension_review/rev18/parents_final_env"
    prow = []
    for b in ("k1", "k4", "all"):
        for regime in ("500k_mean", "5M_mean"):
            cond = c[f"{regime}_{b}"]
            for s in range(20):
                parent = agg(pe / f"{b}_seed{s}")["mean_interception_rate"]
                fail = 1 - int(cond["seeds"][s] >= SUCCESS)
                prow.append((b, regime, s, parent, fail, cond["seeds"][s]))
    res["parent_rows"] = prow
    xs = np.array([[1, 0 if b == "k1" else 1, p, (0 if b == "k1" else 1) * p, 1 if r == "5M_mean" else 0]
                   for b, r, s, p, f, v in prow], float)
    ys = np.array([f for *_, f, _ in prow], float)
    res["parent_firth_failure"] = {"terms": ["intercept", "larger_budget", "parent_quality", "larger_x_parent", "5M_regime"],
                                   **firth_logistic(xs, ys)}
    # learning speed and expected cost to a working policy (5M runs)
    speed = {}
    for b, pat in (("k1", "ext_long_k1_5m_seed{s}"), ("k4", "ext_long_k4_5m_seed{s}"), ("all", "ext_long_all_5m_seed{s}")):
        cross = [crossing(pat.format(s=s)) for s in range(5)] + [crossing(f"rev18_mean_{b}_5m_seed{s}") for s in range(5, 20)]
        cond = c[f"5M_mean_{b}"]
        succ_t = [t for t, v in zip(cross, cond["seeds"], strict=True) if v >= SUCCESS and t is not None]
        p = cond["success_rate"]
        mean_t = float(np.mean(succ_t)) if succ_t else None
        expected = (p * mean_t + (1 - p) * 5.0) / p if p > 0 and mean_t is not None else None
        speed[b] = {"T095_all_seeds": cross, "T095_successful_mean": mean_t,
                    "T095_successful_median": float(np.median(succ_t)) if succ_t else None,
                    "success_rate": p, "expected_transitions_to_working_policy_M": expected}
    res["speed_and_cost_5M"] = speed
    (OUT / "rev18_analysis.json").write_text(json.dumps(res, indent=1))
    for k, v in c.items():
        print(f"{k:16s} success {v['successes']:2d}/{v['n']} CP {np.round(v['clopper_pearson_95'],2)} stationary {v['stationary']:2d} mean {v['mean']:.3f} ({v['sd']:.3f})")
    for k, v in tests.items():
        print(f"Fisher {k:38s} p={v:.4g}")
    m = res["pooled_firth_failure"]
    print("pooled Firth:", dict(zip(m["terms"], np.round(m["coef"], 3))), "LR p:", np.round(m["lr_p_values"], 4))
    m = res["parent_firth_failure"]
    print("parent Firth:", dict(zip(m["terms"], np.round(m["coef"], 3))), "LR p:", np.round(m["lr_p_values"], 4))
    for b, v in speed.items():
        print(f"5M {b}: success {v['success_rate']:.2f} T0.95 successful mean {v['T095_successful_mean']} expected-to-working {v['expected_transitions_to_working_policy_M']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
