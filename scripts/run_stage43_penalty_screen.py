#!/usr/bin/env python
"""Run a paired fixed-team validation screen for one reward-penalty finalist."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--method", choices=("da", "dac"), required=True)
    parser.add_argument("--weight", choices=("low", "medium", "high"), required=True)
    parser.add_argument("--episodes", type=int, default=50)
    args = parser.parse_args()
    raw_run = (
        "stage3_relation_distance_final_seed0" if args.method == "da" else "stage4_dac_final_seed0"
    )
    raw = Path(f"runs/{raw_run}/checkpoints/best_mission.pt")
    penalty = Path(
        f"runs/stage4_{args.method}_penalty_{args.weight}_final_seed0/checkpoints/best_mission.pt"
    )
    if not raw.is_file() or not penalty.is_file():
        raise FileNotFoundError("raw and reward-penalty final checkpoints are required")
    output = Path(f"outputs/stage4/safety_screen/{args.method}_reward_{args.weight}")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite penalty screen: {output}")
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "uav_swarm_defense.cli.evaluate_reward_penalty_pair",
            "--raw-checkpoint",
            raw.as_posix(),
            "--penalty-checkpoint",
            penalty.as_posix(),
            "--penalty-config",
            f"configs/stage2/stage4_penalty_{args.weight}.yaml",
            "--env-config",
            "configs/stage2/fixed_team_multi_wave.yaml",
            "--seed-file",
            "configs/evaluation/stage4_validation_seeds.json",
            "--episodes",
            str(args.episodes),
            "--output",
            output.as_posix(),
        ],
        check=False,
    ).returncode


if __name__ == "__main__":
    raise SystemExit(main())
