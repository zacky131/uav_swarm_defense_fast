#!/usr/bin/env python
"""Run the once-only Stage 3 sealed primary matrix after method freeze."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path


def _checkpoint(run_name: str, name: str = "best_mission.pt") -> str:
    path = Path("runs", run_name, "checkpoints", name)
    if not path.is_file():
        raise FileNotFoundError(f"sealed evaluation requires {path}")
    return str(path)


def main() -> int:
    """Evaluate frozen heuristics and every required learned training seed."""
    checkpoints = [
        *[_checkpoint(f"stage27_ippo_fixed_phaseb_full_seed{seed}") for seed in range(5)],
        *[_checkpoint(f"mappo_fixed_seed{seed}", "best.pt") for seed in range(3)],
        *[_checkpoint(f"stage27_mappo_fixed_full_transfer_seed{seed}") for seed in range(5)],
        *[_checkpoint(f"stage27_mappo_fixed_actor_only_seed{seed}") for seed in range(5)],
        *[
            _checkpoint(f"stage3_{method}_final_seed{seed}")
            for method in (
                "deepsets",
                "relation_distance",
                "reachability",
                "reachability_topk",
            )
            for seed in range(5)
        ],
        *[
            _checkpoint(f"stage3_{method}_final_seed{seed}")
            for method in (
                "flat_graph_critic",
                "reachability_graph_critic",
            )
            for seed in range(3)
        ],
    ]
    destination = Path("outputs/stage3/sealed_primary")
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite sealed evaluation directory {destination}")
    command = [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.compare_algorithms",
        "--env-config",
        "configs/stage2/fixed_team_multi_wave.yaml",
        "--seed-file",
        "configs/evaluation/stage3_sealed_test_seeds.json",
        "--heuristics",
        "random",
        "assignment_policy",
        "earliest_penetration",
        "reachability_greedy",
        "--checkpoints",
        *checkpoints,
        "--output",
        str(destination),
        "--device",
        "cuda",
    ]
    child_environment = os.environ.copy()
    child_environment["OMP_NUM_THREADS"] = "1"
    child_environment["MKL_NUM_THREADS"] = "1"
    child_environment["OPENBLAS_NUM_THREADS"] = "1"
    return subprocess.run(
        command,
        check=False,
        env=child_environment,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
