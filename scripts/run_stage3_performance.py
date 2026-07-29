#!/usr/bin/env python
"""Run isolated Stage 3 actor/critic latency and memory benchmarks."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

CHECKPOINTS = {
    "f0_ippo": ("stage27_ippo_fixed_phaseb_full_seed0", "best_mission.pt"),
    "c0_m1_mappo": ("mappo_fixed_seed0", "best.pt"),
    "c1_m2_mappo": ("stage27_mappo_fixed_full_transfer_seed0", "best_mission.pt"),
    "c1_m2_actor_only": ("stage27_mappo_fixed_actor_only_seed0", "best_mission.pt"),
    "s1_deepsets": ("stage3_deepsets_final_seed0", "best_mission.pt"),
    "g2_relation_distance": (
        "stage3_relation_distance_final_seed0",
        "best_mission.pt",
    ),
    "g4_reachability": ("stage3_reachability_final_seed0", "best_mission.pt"),
    "g5_reachability_topk": (
        "stage3_reachability_topk_final_seed0",
        "best_mission.pt",
    ),
    "gc_flat_actor": (
        "stage3_flat_graph_critic_final_seed0",
        "best_mission.pt",
    ),
    "gac_reachability": (
        "stage3_reachability_graph_critic_final_seed0",
        "best_mission.pt",
    ),
}


def main() -> int:
    """Benchmark one representative seed per architecture without concurrency."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    root = Path("outputs/stage3/performance")
    root.mkdir(parents=True, exist_ok=True)
    for label, (run_name, checkpoint_name) in CHECKPOINTS.items():
        checkpoint = Path("runs", run_name, "checkpoints", checkpoint_name)
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        destination = root / f"{label}.json"
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite performance output {destination}")
        status = subprocess.run(
            [
                sys.executable,
                "-m",
                "uav_swarm_defense.cli.benchmark_policy_inference",
                str(checkpoint),
                "--iterations",
                str(args.iterations),
                "--output",
                str(destination),
            ],
            check=False,
            stdout=subprocess.DEVNULL,
        ).returncode
        if status:
            raise RuntimeError(f"performance benchmark failed for {label}: {status}")
        print(f"finished {label}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
