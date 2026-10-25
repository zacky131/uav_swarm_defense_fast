"""rev19 re-analysis of existing results (no training).

1. Learning speed at the 0.90 working-policy threshold for every reported crossing.
2. Firth-penalized logistic models fitted separately per training regime (500k and 5M runs of a
   seed share a bridge parent, so pooling both regimes double-counts that parent).
3. Independent-seed bootstrap intervals for the 500k k=1 minus k=2 stress-test differences
   (each budget has its own bridge parents, so pairing by seed index carries no information).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from analyze_rev18 import firth_logistic

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reports/extension_review/rev19"
THRESHOLD = 0.90


def crossing(run: str, threshold: float = THRESHOLD) -> float | None:
    rows = sorted(csv.DictReader(open(ROOT / "runs" / run / "evaluation_metrics.csv")), key=lambda r: int(r["global_step"]))
    return next((int(r["global_step"]) / 1e6 for r in rows if float(r["mean_interception_rate"]) >= threshold), None)


def speed() -> dict:
    groups = {
        "500k_k1": [f"kbs_topk_k1_final_seed{s}" for s in range(5)],
        "500k_k2": [f"stage3_relation_distance_final_seed{s}" for s in range(5)],
        "500k_k4": [f"kbs_topk_k4_final_seed{s}" for s in range(5)],
        "500k_all": [f"kbs_topk_all_valid_final_seed{s}" for s in range(5)],
        "5M_default_k4": [f"ext_long_k4_5m_seed{s}" for s in range(5)],
        "5M_default_all": [f"ext_long_all_5m_seed{s}" for s in range(5)],
        "5M_tuned_k4": [f"rev17_hp_k4_lr1e4_ent003_5m_seed{s}" for s in range(5)],
        "5M_tuned_all": [f"rev17_hp_all_lr1e4_ent003_5m_seed{s}" for s in range(5)],
    }
    for b in ("magat", "casec", "deepsets", "flat_m2"):
        groups[f"5M_base_{b}"] = [f"rev17_base_{b}_5m_seed{s}" for s in range(5)]
    return {name: [crossing(r) for r in runs] for name, runs in groups.items()}


def firth_per_regime() -> dict:
    conditions = json.loads((ROOT / "reports/extension_review/rev18/rev18_analysis.json").read_text())["conditions"]
    out = {}
    for regime in ("500k", "5M"):
        rows = []
        for key, cond in conditions.items():
            if not key.startswith(regime + "_") or key == "5M_mean_k2":
                continue
            larger = 0 if key.endswith("k1") else 1
            maximum = 1 if "_max_" in key else 0
            rows += [(1, larger, maximum, 1 - int(x >= THRESHOLD)) for x in cond["seeds"]]
        arr = np.array(rows, float)
        cols = [0, 1, 2] if arr[:, 2].any() else [0, 1]
        terms = ["intercept", "larger_budget", "max_aggregation"][: len(cols)]
        out[regime] = {"terms": terms, "coding": "binary indicators; larger_budget = k4 or all-valid versus k1",
                       **firth_logistic(arr[:, cols], arr[:, 3]), "n": len(rows)}
    return out


def ood_independent() -> dict:
    rng = np.random.default_rng(462)
    diffs = {r["condition"]: [float(x) for x in r["paired_seed_differences"].split(";")]
             for r in csv.DictReader(open(ROOT / "reports/kbs_k1_ood_paired_differences.csv")) if r["comparison"] == "k=1 - k=2"}
    out = {}
    for r in csv.DictReader(open(ROOT / "reports/kbs_k1_ood_results.csv")):
        k1 = np.array([float(r[f"seed_{s}"]) for s in range(5)])
        k2 = k1 - np.array(diffs[r["condition"]])
        boot = [rng.choice(k1, 5).mean() - rng.choice(k2, 5).mean() for _ in range(10000)]
        out[r["condition"]] = {"k1_mean": k1.mean(), "k2_mean": k2.mean(), "difference": k1.mean() - k2.mean(),
                               "independent_95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"speed_T090": speed(), "firth_per_regime": firth_per_regime(), "ood_500k_independent": ood_independent()}
    (OUT / "rev19_reanalysis.json").write_text(json.dumps(res, indent=1))
    for k, v in res["speed_T090"].items():
        print(f"{k:18s}", v)
    for k, v in res["firth_per_regime"].items():
        print(k, dict(zip(v["terms"], np.round(v["coef"], 2))), "SE", np.round(v["se"], 2), "LR p", v["lr_p_values"], "n", v["n"])
    for k, v in res["ood_500k_independent"].items():
        print(f"{k:28s} {v['difference']:+.4f} [{v['independent_95'][0]:+.4f}, {v['independent_95'][1]:+.4f}]")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
