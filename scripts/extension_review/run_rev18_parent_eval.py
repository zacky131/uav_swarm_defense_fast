"""Evaluate every bridge parent of the 20-seed k=1, k=4, all-valid conditions in the final
environment before fixed-team training (validation scenarios, 50 episodes). Read-only."""

import json
from pathlib import Path

import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.evaluation.checkpoint_evaluator import evaluate_checkpoint

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/extension_review/rev18/parents_final_env"
env = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
seeds = json.loads((ROOT / "configs/evaluation/stage3_validation_seeds.json").read_text())
old = {"k1": "kbs_topk_k1_bridge", "k4": "kbs_topk_k4_bridge", "all": "kbs_topk_all_valid_bridge"}
for b in ("k1", "k4", "all"):
    for s in range(20):
        run = f"{old[b]}_seed{s}" if s < 5 else f"rev18_bridge_{b}_seed{s}"
        target = OUT / f"{b}_seed{s}"
        if (target / "aggregate_metrics.json").is_file():
            continue
        _, summary = evaluate_checkpoint(ROOT / f"runs/{run}/checkpoints/best_mission.pt", env, seeds, target,
                                         torch.device("cuda"))
        print(b, s, run, round(summary["mean_interception_rate"], 4), flush=True)
print("PARENTS DONE")
