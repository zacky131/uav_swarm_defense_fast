#!/usr/bin/env python
"""Run the frozen-weight reachability sparsity intervention study."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(command: list[str]) -> None:
    status = subprocess.run(
        command,
        check=False,
        stdout=subprocess.DEVNULL,
    ).returncode
    if status:
        raise RuntimeError(f"sparsity command failed with status {status}: {command}")


def main() -> int:
    """Evaluate k=1,2,4,8,full without changing checkpoint weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        default=("runs/stage3_reachability_topk_final_seed0/checkpoints/best_mission.pt"),
    )
    parser.add_argument("--iterations", type=int, default=200)
    args = parser.parse_args()
    checkpoint = Path(args.checkpoint)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    root = Path("outputs/stage3/sparsity")
    for top_k in (1, 2, 4, 8, 0):
        label = "full" if top_k == 0 else f"k{top_k}"
        destination = root / label
        if destination.exists():
            raise FileExistsError(f"refusing to overwrite sparsity output {destination}")
        _run(
            [
                sys.executable,
                "-m",
                "uav_swarm_defense.cli.evaluate_checkpoint",
                "--checkpoint",
                str(checkpoint),
                "--env-config",
                "configs/stage2/fixed_layout_mixed_curriculum.yaml",
                "--seed-file",
                "configs/evaluation/stage3_development_seeds.json",
                "--output",
                str(destination / "evaluation"),
                "--device",
                "cuda",
                "--actor-top-k",
                str(top_k),
            ]
        )
        _run(
            [
                sys.executable,
                "-m",
                "uav_swarm_defense.cli.export_graph_diagnostics",
                str(checkpoint),
                "--env-config",
                "configs/stage2/fixed_layout_mixed_curriculum.yaml",
                "--seed-file",
                "configs/evaluation/stage3_development_seeds.json",
                "--output",
                str(destination / "graph_diagnostics.json"),
                "--device",
                "cuda",
                "--actor-top-k",
                str(top_k),
            ]
        )
        _run(
            [
                sys.executable,
                "-m",
                "uav_swarm_defense.cli.benchmark_policy_inference",
                str(checkpoint),
                "--iterations",
                str(args.iterations),
                "--output",
                str(destination / "inference.json"),
                "--actor-top-k",
                str(top_k),
            ]
        )
        print(f"finished {label}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
