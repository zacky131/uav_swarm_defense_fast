#!/usr/bin/env python
"""Guarded observed-reachability ablation training; oracle is intentionally absent."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

VARIANTS = (
    "observed",
    "t_pen",
    "t_int",
    "rho",
    "t_pen_t_int",
    "confidence_age",
    "reliability_gated",
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bridge", "final"))
    parser.add_argument("--variants", nargs="+", choices=VARIANTS, default=VARIANTS)
    parser.add_argument("--seeds", nargs="+", type=int, default=(0,))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    for variant in args.variants:
        for seed in args.seeds:
            run_name = f"stage4_reach_{variant}_{args.phase}_seed{seed}"
            command = [
                "conda",
                "run",
                "-n",
                "zacks",
                "python",
                "-m",
                "uav_swarm_defense.cli.train",
                "--learning-config",
                "configs/learning/stage4_reachability_m2.yaml",
                "--env-config",
                (
                    "configs/stage2/fixed_layout_mixed_curriculum.yaml"
                    if args.phase == "bridge"
                    else "configs/stage2/fixed_team_multi_wave.yaml"
                ),
                "--run-name",
                run_name,
                "--seed",
                str(seed),
                "--total-steps",
                "200000" if args.phase == "bridge" else "500000",
                "--reachability-variant",
                variant,
            ]
            if args.phase == "final":
                parent = Path(
                    f"runs/stage4_reach_{variant}_bridge_seed{seed}/checkpoints/best_mission.pt"
                )
                if not parent.is_file():
                    raise FileNotFoundError(parent)
                command.extend(
                    [
                        "--initialize-from",
                        parent.as_posix(),
                        "--transfer-mode",
                        "actor_and_critic",
                    ]
                )
            destination = Path("runs") / run_name
            if destination.exists():
                raise FileExistsError(f"refusing existing diagnostic run: {destination}")
            if not args.execute:
                print(" ".join(command))
                continue
            status = subprocess.run(command, check=False).returncode
            if status:
                return status
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
