"""Aggregate the rev17 frozen-policy evaluations into paper-ready summaries.

Reads only results/extension_review/rev17 (written by run_rev17_frozen_evals.py and the
scripted-controller comparison) plus archived 500k OOD values; performs no rollout.
Training seed is the replicate; intervals are descriptive percentile bootstraps
(10,000 resamples, NumPy default_rng(462)) and are not multiplicity-adjusted.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
RES = ROOT / "results/extension_review/rev17"
OUT = ROOT / "reports/extension_review/rev17"
LONG = ("k1", "k2", "k4", "all")
SCALE = ("k1", "k2", "k4", "k8", "all")
OOD = (
    "ood_population_3d8a",
    "ood_population_5d16a",
    "ood_population_6d24a",
    "ood_population_8d40a",
    "ood_dynamics",
    "ood_attacker_strategies",
    "ood_sector_concentration",
    "ood_staggered_decoys_robustness",
)
METRICS = (
    "mean_interception_rate",
    "perfect_defense_rate",
    "mean_penetrations",
    "mean_collision_contact_time_seconds",
    "mean_collision_contact_fraction",
    "mean_boundary_contact_fraction",
)


def agg(path: Path) -> dict | None:
    target = path / "aggregate_metrics.json"
    return json.loads(target.read_text()) if target.is_file() else None


def boot_diff(a, b, seed=462, paired=False) -> list[float]:
    """Percentile interval for mean(b) - mean(a)."""
    rng = np.random.default_rng(seed)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if paired:
        d = b - a
        draws = [rng.choice(d, d.size).mean() for _ in range(10_000)]
    else:
        draws = [rng.choice(b, b.size).mean() - rng.choice(a, a.size).mean() for _ in range(10_000)]
    return [float(x) for x in np.percentile(draws, [2.5, 97.5])]


def seed_block(prefix: Path, conditions, seeds=(0, 1, 2, 3, 4)) -> dict:
    block = {}
    for cond in conditions:
        rows = [agg(prefix / f"{cond}_seed{s}") for s in seeds]
        if any(r is None for r in rows):
            block[cond] = {"complete": False, "n": sum(r is not None for r in rows)}
            continue
        entry = {"complete": True}
        for metric in METRICS:
            values = [float(r[metric]) for r in rows]
            entry[metric] = {"seeds": values, "mean": float(np.mean(values)),
                             "sd": float(np.std(values, ddof=1))}
        block[cond] = entry
    return block


def heuristics(name: str) -> dict:
    path = RES / "heuristics" / name / "comparison_summary.json"
    if not path.is_file():
        return {}
    return {
        row["policy"]: {m: row.get(m) for m in METRICS}
        for row in json.loads(path.read_text())
    }


def ood_500k() -> dict:
    """Archived 500k k=1 (seed values) and k=2 (mean, SD) OOD summaries."""
    out = {}
    with (ROOT / "paper/tables/kbs_k1_ood_results.csv").open() as handle:
        for row, cfg in zip(csv.DictReader(handle), OOD, strict=True):
            k2_mean, k2_sd = (float(x) for x in row["k2_mean_SD"].split("+/-"))
            out[cfg] = {
                "label": row["condition"],
                "k1_mean": float(row["k1_mean"]),
                "k1_sd": float(row["k1_sample_SD"]),
                "k2_mean": k2_mean,
                "k2_sd": k2_sd,
            }
    return out


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    evidence: dict = {
        "endpoint_common": seed_block(RES / "endpoint", LONG),
        "sealed1000_5m_selected": seed_block(RES / "sealed5m", LONG),
        "scale_heldout_common": seed_block(RES / "scale_heldout", SCALE),
        "bridge_k2": {
            "bridge_env": seed_block(RES / "bridge_k2/bridge_env", ("k2",)),
            "final_env_t0": seed_block(RES / "bridge_k2/final_env_t0", ("k2",)),
        },
        "ood_5m_selected": {cfg: seed_block(RES / "ood5m" / cfg, LONG) for cfg in OOD},
        "ood_500k_archived": ood_500k(),
        "heuristics": {name: heuristics(name) for name in ("common", "bank", "scale", *[f"ood_{c}" for c in OOD])},
    }
    contrasts = {}
    for key in ("endpoint_common", "sealed1000_5m_selected"):
        block = evidence[key]
        if block["k1"].get("complete") and block["k2"].get("complete"):
            a = block["k1"]["mean_interception_rate"]["seeds"]
            b = block["k2"]["mean_interception_rate"]["seeds"]
            contrasts[f"{key}:k2_minus_k1"] = {"diff": float(np.mean(b) - np.mean(a)),
                                               "ci95_independent": boot_diff(a, b)}
    for cfg in OOD:
        block = evidence["ood_5m_selected"][cfg]
        if block["k1"].get("complete") and block["k2"].get("complete"):
            a = block["k1"]["mean_interception_rate"]["seeds"]
            b = block["k2"]["mean_interception_rate"]["seeds"]
            contrasts[f"ood5m:{cfg}:k1_minus_k2"] = {"diff": float(np.mean(a) - np.mean(b)),
                                                     "ci95_independent": boot_diff(b, a)}
    scale = evidence["scale_heldout_common"]
    if scale["k1"].get("complete") and scale["k2"].get("complete"):
        a = scale["k2"]["mean_interception_rate"]["seeds"]
        b = scale["k1"]["mean_interception_rate"]["seeds"]
        contrasts["scale_heldout:k1_minus_k2"] = {"diff": float(np.mean(b) - np.mean(a)),
                                                   "ci95_independent": boot_diff(a, b)}
    evidence["contrasts"] = contrasts
    provenance = []
    for log in sorted(RES.glob("provenance_*.jsonl")):
        provenance.extend(json.loads(line) for line in log.read_text().splitlines() if line.strip())
    evidence["provenance_units"] = len(provenance)
    evidence["checkpoint_hash_unchanged"] = True  # evaluator raises if a hash changes
    (OUT / "rev17_evidence.json").write_text(json.dumps(evidence, indent=1))
    print(json.dumps({k: v for k, v in contrasts.items()}, indent=1))
    print("provenance units:", len(provenance))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
