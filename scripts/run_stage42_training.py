#!/usr/bin/env python
"""Guarded Stage 4.2 observed and non-deployable oracle diagnostic training."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from io import BufferedWriter
from pathlib import Path

VARIANTS = (
    "observed",
    "oracle",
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
    parser.add_argument("--max-parallel", type=int, default=5)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    jobs: list[tuple[str, list[str]]] = []
    for variant in args.variants:
        for seed in args.seeds:
            if args.phase == "final" and variant != "oracle":
                marker = Path("reports/stage42_retention_freeze.json")
                if not marker.is_file():
                    raise FileNotFoundError(
                        "freeze the validation-selected reachability variants before final runs"
                    )
                import json

                retained = json.loads(marker.read_text(encoding="utf-8"))[
                    "retained_observed_variants"
                ]
                if variant not in retained:
                    raise ValueError(f"{variant} was not retained on validation")
            run_name = f"stage4_reach_{variant}_{args.phase}_seed{seed}"
            oracle = variant == "oracle"
            command = [
                "conda",
                "run",
                "-n",
                "zacks",
                "python",
                "-m",
                (
                    "uav_swarm_defense.cli.train_oracle_reachability_diagnostic"
                    if oracle
                    else "uav_swarm_defense.cli.train"
                ),
                "--learning-config",
                (
                    "configs/learning/stage4_oracle_reachability_m2.yaml"
                    if oracle
                    else "configs/learning/stage4_reachability_m2.yaml"
                ),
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
            ]
            if not oracle:
                command.extend(["--reachability-variant", variant])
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
            jobs.append((run_name, command))
    if not args.execute:
        return 0
    logs = Path("outputs/stage4/logs")
    logs.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    pending = jobs.copy()
    active: list[tuple[str, subprocess.Popen[bytes], BufferedWriter]] = []
    failures: list[str] = []
    while pending or active:
        while pending and len(active) < args.max_parallel:
            name, command = pending.pop(0)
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
        raise RuntimeError(f"Stage 4.2 jobs failed: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
