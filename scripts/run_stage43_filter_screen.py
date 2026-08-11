#!/usr/bin/env python
"""Evaluate CBF and MPC candidates on validation without opening safety test."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--seed-file",
        default="configs/evaluation/stage4_validation_seeds.json",
    )
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    checkpoints = {
        "da": Path("runs/stage3_relation_distance_final_seed0/checkpoints/best_mission.pt"),
        "dac": Path("runs/stage4_dac_final_seed0/checkpoints/best_mission.pt"),
    }
    filters = {
        "cbf": "configs/safety/cbf_default.yaml",
        "mpc": "configs/safety/mpc_default.yaml",
    }
    for method, checkpoint in checkpoints.items():
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        for name, config in filters.items():
            output = Path(f"outputs/stage4/safety_screen/{method}_{name}")
            if output.exists():
                raise FileExistsError(f"refusing to overwrite safety screen: {output}")
            command = [
                sys.executable,
                "-m",
                "uav_swarm_defense.cli.evaluate_with_safety_filter",
                "--checkpoint",
                checkpoint.as_posix(),
                "--safety-filter",
                name,
                "--safety-config",
                config,
                "--env-config",
                "configs/stage2/fixed_team_multi_wave.yaml",
                "--seed-file",
                args.seed_file,
                "--episodes",
                str(args.episodes),
                "--output",
                output.as_posix(),
            ]
            status = subprocess.run(command, check=False).returncode
            if status:
                return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
