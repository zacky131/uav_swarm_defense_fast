#!/usr/bin/env python
"""Evaluate one frozen Stage 3 proposal and controls on the OOD suite."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

OOD_CONFIGS = (
    "ood_population_3d8a",
    "ood_population_5d16a",
    "ood_population_6d24a",
    "ood_population_8d40a",
    "ood_dynamics",
    "ood_attacker_strategies",
    "ood_sector_concentration",
    "ood_staggered_decoys_robustness",
)
POPULATION_CONFIGS = {name for name in OOD_CONFIGS if name.startswith("ood_population")}


def _checkpoint(run_name: str) -> str:
    path = Path("runs", run_name, "checkpoints", "best_mission.pt")
    if not path.is_file():
        raise FileNotFoundError(f"OOD evaluation requires {path}")
    return str(path)


def _command(config_name: str, proposed: str) -> list[str]:
    checkpoints = [
        *[_checkpoint(f"stage3_{proposed}_final_seed{seed}") for seed in range(5)],
        *[_checkpoint(f"stage3_relation_distance_final_seed{seed}") for seed in range(5)],
    ]
    if config_name not in POPULATION_CONFIGS:
        checkpoints.extend(
            _checkpoint(f"stage27_ippo_fixed_phaseb_full_seed{seed}") for seed in range(5)
        )
    return [
        sys.executable,
        "-m",
        "uav_swarm_defense.cli.compare_algorithms",
        "--env-config",
        f"configs/stage3/{config_name}.yaml",
        "--seed-file",
        "configs/evaluation/stage3_ood_test_seeds.json",
        "--heuristics",
        "assignment_policy",
        "--checkpoints",
        *checkpoints,
        "--output",
        f"outputs/stage3/ood/{config_name}",
        "--device",
        "cuda",
    ]


def main() -> int:
    """Run independent OOD environments concurrently with bounded fan-out."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--proposed",
        choices=("reachability", "reachability_topk"),
        required=True,
    )
    parser.add_argument("--max-parallel", type=int, default=4)
    args = parser.parse_args()
    pending = list(OOD_CONFIGS)
    active: list[tuple[str, subprocess.Popen[bytes]]] = []
    failures: list[str] = []
    child_environment = os.environ.copy()
    child_environment["OMP_NUM_THREADS"] = "1"
    child_environment["MKL_NUM_THREADS"] = "1"
    child_environment["OPENBLAS_NUM_THREADS"] = "1"
    while pending or active:
        while pending and len(active) < args.max_parallel:
            name = pending.pop(0)
            destination = Path("outputs/stage3/ood", name)
            required = (
                destination / "comparison_summary.json",
                destination / "paired_episode_metrics.csv",
            )
            if all(path.is_file() for path in required):
                continue
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite incomplete OOD output {destination}")
            process = subprocess.Popen(
                _command(name, args.proposed),
                env=child_environment,
            )
            active.append((name, process))
            print(f"started {name}", flush=True)
        time.sleep(1)
        for item in active.copy():
            name, process = item
            status = process.poll()
            if status is None:
                continue
            active.remove(item)
            print(f"finished {name}: {status}", flush=True)
            if status:
                failures.append(name)
    if failures:
        raise RuntimeError(f"OOD evaluations failed: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
