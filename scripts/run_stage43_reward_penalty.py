#!/usr/bin/env python
"""Train Stage 4 reward-penalty sensitivity controls from frozen bridge parents."""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path

CONFIG = {
    "da": "configs/learning/stage4_distance_m2.yaml",
    "dac": "configs/learning/stage4_distance_graph_actor_critic.yaml",
}
ENVIRONMENT = {
    "low": "configs/stage2/stage4_penalty_low.yaml",
    "medium": "configs/stage2/stage4_penalty_medium.yaml",
    "high": "configs/stage2/stage4_penalty_high.yaml",
}


def parent(method: str, seed: int) -> Path:
    if method == "dac":
        return Path(f"runs/stage4_dac_bridge_seed{seed}/checkpoints/best_mission.pt")
    bridge = (
        "stage3_p1_relation_distance_phaseb_seed0"
        if seed == 0
        else f"stage3_relation_distance_phaseb_seed{seed}"
    )
    return Path("runs") / bridge / "checkpoints/best_mission.pt"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--methods", nargs="+", choices=("da", "dac"), default=("da", "dac"))
    parser.add_argument(
        "--weights",
        nargs="+",
        choices=("low", "medium", "high"),
        default=("low", "medium", "high"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=(0,))
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    commands: list[list[str]] = []
    for method in args.methods:
        for weight in args.weights:
            for seed in args.seeds:
                source = parent(method, seed)
                if not source.is_file():
                    raise FileNotFoundError(source)
                run_name = f"stage4_{method}_penalty_{weight}_seed{seed}"
                destination = Path("runs") / run_name
                if destination.exists():
                    raise FileExistsError(
                        f"refusing to append to reward-penalty run: {destination}"
                    )
                commands.append(
                    [
                        "conda",
                        "run",
                        "-n",
                        "zacks",
                        "python",
                        "-m",
                        "uav_swarm_defense.cli.train",
                        "--learning-config",
                        CONFIG[method],
                        "--env-config",
                        ENVIRONMENT[weight],
                        "--run-name",
                        run_name,
                        "--seed",
                        str(seed),
                        "--total-steps",
                        "500000",
                        "--initialize-from",
                        source.as_posix(),
                        "--transfer-mode",
                        "actor_and_critic",
                    ]
                )
    if not args.execute:
        for command in commands:
            print(" ".join(command))
        return 0
    for command in commands:
        status = subprocess.run(command, check=False).returncode
        if status:
            raise RuntimeError(f"reward-penalty job failed with status {status}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
