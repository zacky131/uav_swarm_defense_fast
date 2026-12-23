"""Exact 100-common / 400-bank / 1000-sealed evaluation matching run_rev18_evals.py."""

from __future__ import annotations

import concurrent.futures
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint
from uav_swarm_defense.learning.checkpointing import load_checkpoint

ROOT = Path(__file__).resolve().parents[2]
SETS = {
    "common": ROOT / "configs/evaluation/stage3_sealed_test_seeds.json",
    "bank": ROOT / "configs/evaluation/kbs_confirmatory_test_seeds.json",
    "sealed": ROOT / "paper/reproducibility/sealed_eval_manifest/scenarios.json",
}


def load_seeds(path: Path) -> list[int]:
    data = json.loads(path.read_text())
    return [int(s) for s in (data["seeds"] if isinstance(data, dict) else data)]


def eval_one(args: tuple[str, str, str]) -> dict:
    run_name, split_name, out_root = args
    torch.set_num_threads(1)
    dev = torch.device("cpu")
    ckpt = ROOT / "runs" / run_name / "checkpoints" / "best_constrained.pt"
    seeds = load_seeds(SETS[split_name])
    data = load_checkpoint(ckpt, dev)
    env = EnvironmentConfig.model_validate(data["environment_config"])
    out_dir = Path(out_root) / split_name / run_name
    t0 = time.perf_counter()
    _, summary = evaluate_checkpoint(ckpt, env, seeds, out_dir, dev)
    return {
        "run": run_name,
        "split": split_name,
        "episodes": len(seeds),
        "interception": float(summary["mean_interception_rate"]),
        "perfect": float(summary["perfect_defense_rate"]),
        "distance": float(summary.get("mean_total_distance_traveled", 0.0)),
        "collision_frac": float(summary["mean_collision_contact_fraction"]),
        "boundary_frac": float(summary["mean_boundary_contact_fraction"]),
        "seconds": round(time.perf_counter() - t0, 1),
    }


def main() -> int:
    mode = sys.argv[1]
    if mode == "b1":
        out_root = str(ROOT / "results/revision_1/workstream_b/filtered_mlp_70k_exact")
        runs = [f"r1_filtered_mlp70k_k1_final_seed{s}" for s in range(5)]
        splits = ["common", "bank", "sealed"]
    elif mode == "b2":
        out_root = str(ROOT / "results/revision_1/workstream_b/cont10m_exact")
        runs = [
            "r1_cont10m_k4_stat_seed1", "r1_cont10m_k4_stat_seed3", "r1_cont10m_k4_stat_seed5",
            "r1_cont10m_k4_act_seed8", "r1_cont10m_k4_act_seed16",
            "r1_cont10m_all_stat_seed5", "r1_cont10m_all_stat_seed12", "r1_cont10m_all_stat_seed18",
            "r1_cont10m_all_act_seed4", "r1_cont10m_all_act_seed16",
        ]
        splits = ["sealed"]
    else:
        raise ValueError(mode)

    tasks = [(r, sp, out_root) for sp in splits for r in runs]
    print(f"Running {len(tasks)} exact evaluations ({mode}) across up to 10 CPU workers...", flush=True)
    with concurrent.futures.ProcessPoolExecutor(max_workers=min(10, len(tasks))) as ex:
        rows = list(ex.map(eval_one, tasks))

    by_split: dict[str, list[dict]] = {}
    for r in rows:
        by_split.setdefault(r["split"], []).append(r)

    summary = {"mode": mode, "splits": {}}
    for sp, items in by_split.items():
        items.sort(key=lambda x: x["run"])
        vals = [x["interception"] for x in items]
        summary["splits"][sp] = {
            "episodes": items[0]["episodes"],
            "mean": float(np.mean(vals)),
            "sd": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "working_ge_090": int(sum(v >= 0.90 for v in vals)),
            "n": len(vals),
            "per_run": items,
        }
        print(f"\n=== {mode.upper()} {sp} ({items[0]['episodes']} episodes) ===", flush=True)
        for x in items:
            print(f"  {x['run']:34s}: inter={x['interception']:.4f}, perf={x['perfect']:.3f}, dist={x['distance']:6.1f}, "
                  f"coll={x['collision_frac']:.4f}, bnd={x['boundary_frac']:.4f} ({x['seconds']}s)", flush=True)
        print(f"  SUMMARY: mean={np.mean(vals):.3f} ({np.std(vals, ddof=1):.3f}), working>=0.90: {sum(v>=0.90 for v in vals)}/{len(vals)}", flush=True)

    out_json = Path(out_root) / f"{mode}_exact_summary.json"
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2))
    print(f"\nSaved to {out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
