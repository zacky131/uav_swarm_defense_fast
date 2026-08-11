#!/usr/bin/env python
"""Train guarded Stage 4 reward-penalty bridge and fixed-team controls."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from io import BufferedWriter
from pathlib import Path

CONFIG = {
    "da": "configs/learning/stage4_distance_m2.yaml",
    "dac": "configs/learning/stage4_distance_graph_actor_critic.yaml",
}
FINAL_ENVIRONMENT = {
    "low": "configs/stage2/stage4_penalty_low.yaml",
    "medium": "configs/stage2/stage4_penalty_medium.yaml",
    "high": "configs/stage2/stage4_penalty_high.yaml",
}
BRIDGE_ENVIRONMENT = {
    weight: f"configs/stage2/stage4_penalty_{weight}_bridge.yaml" for weight in FINAL_ENVIRONMENT
}


def base_parent(method: str, seed: int) -> Path:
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
    parser.add_argument("phase", choices=("bridge", "final"))
    parser.add_argument("--methods", nargs="+", choices=("da", "dac"), default=("da", "dac"))
    parser.add_argument(
        "--weights",
        nargs="+",
        choices=("low", "medium", "high"),
        default=("low", "medium", "high"),
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=(0,))
    parser.add_argument("--max-parallel", type=int, default=2)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    commands: list[list[str]] = []
    for method in args.methods:
        for weight in args.weights:
            for seed in args.seeds:
                if args.phase == "bridge":
                    source = base_parent(method, seed)
                else:
                    source = Path(
                        f"runs/stage4_{method}_penalty_{weight}_bridge_seed{seed}/"
                        "checkpoints/best_mission.pt"
                    )
                if not source.is_file():
                    raise FileNotFoundError(source)
                run_name = f"stage4_{method}_penalty_{weight}_{args.phase}_seed{seed}"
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
                        (
                            BRIDGE_ENVIRONMENT[weight]
                            if args.phase == "bridge"
                            else FINAL_ENVIRONMENT[weight]
                        ),
                        "--run-name",
                        run_name,
                        "--seed",
                        str(seed),
                        "--total-steps",
                        "200000" if args.phase == "bridge" else "500000",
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
    logs = Path("outputs/stage4/logs")
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    pending = commands.copy()
    active: list[tuple[str, subprocess.Popen[bytes], BufferedWriter]] = []
    failures: list[str] = []
    while pending or active:
        while pending and len(active) < args.max_parallel:
            command = pending.pop(0)
            name = command[command.index("--run-name") + 1]
            log = (logs / f"{name}.log").open("wb")
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            active.append((name, process, log))
            print(f"started {name}", flush=True)
        time.sleep(1)
        for item in active.copy():
            name, process, log = item
            status = process.poll()
            if status is None:
                continue
            log.close()
            active.remove(item)
            print(f"finished {name}: {status}", flush=True)
            if status:
                failures.append(name)
    if failures:
        raise RuntimeError(f"reward-penalty jobs failed: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
