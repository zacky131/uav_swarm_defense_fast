#!/usr/bin/env python
"""Guarded Stage 4.1 distance/critic confirmation launcher."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from dataclasses import dataclass
from io import BufferedWriter
from pathlib import Path


@dataclass(frozen=True)
class Job:
    """One immutable run-directory training request."""

    method: str
    seed: int
    phase: str
    config: str
    steps: int

    @property
    def run_name(self) -> str:
        return f"stage4_{self.method}_{self.phase}_seed{self.seed}"

    @property
    def parent(self) -> Path | None:
        if self.phase == "bridge":
            return None
        return (
            Path("runs")
            / f"stage4_{self.method}_bridge_seed{self.seed}/checkpoints/best_mission.pt"
        )

    def command(self) -> list[str]:
        command = [
            "conda",
            "run",
            "-n",
            "zacks",
            "python",
            "-m",
            "uav_swarm_defense.cli.train",
            "--learning-config",
            self.config,
            "--env-config",
            (
                "configs/stage2/fixed_layout_mixed_curriculum.yaml"
                if self.phase == "bridge"
                else "configs/stage2/fixed_team_multi_wave.yaml"
            ),
            "--run-name",
            self.run_name,
            "--seed",
            str(self.seed),
            "--total-steps",
            str(self.steps),
        ]
        if self.parent is not None:
            command.extend(
                [
                    "--initialize-from",
                    self.parent.as_posix(),
                    "--transfer-mode",
                    "actor_and_critic",
                ]
            )
        return command


CONFIGS = {
    "dac": "configs/learning/stage4_distance_graph_actor_critic.yaml",
    "dc": "configs/learning/stage4_flat_graph_critic.yaml",
    "rac": "configs/learning/stage4_reachability_graph_actor_critic.yaml",
}


def matrix(phase: str) -> list[Job]:
    """Return the frozen five-seed launcher matrix for one curriculum phase."""
    seeds = {
        "dac": range(5),
        # Frozen Stage 3 D-C/R-AC seeds 0..2 are retained; complete 3..4.
        "dc": range(3, 5),
        "rac": range(3, 5),
    }
    steps = 200_000 if phase == "bridge" else 500_000
    return [
        Job(method, seed, phase, CONFIGS[method], steps)
        for method, method_seeds in seeds.items()
        for seed in method_seeds
    ]


def complete(job: Job) -> bool:
    """Validate an existing run strictly or report that it is absent."""
    run = Path("runs") / job.run_name
    if not run.exists():
        return False
    required = (
        run / "manifest.json",
        run / "training_metrics.csv",
        run / "evaluation_metrics.csv",
        run / "checkpoints/best_mission.pt",
        run / "checkpoints/latest.pt",
    )
    if not all(path.is_file() for path in required):
        raise RuntimeError(f"refusing incomplete existing run: {run}")
    lines = (run / "training_metrics.csv").read_text(encoding="utf-8").splitlines()
    if len(lines) < 2 or int(lines[-1].split(",", 1)[0]) != job.steps:
        raise RuntimeError(f"refusing run with unexpected transition budget: {run}")
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("bridge", "final"))
    parser.add_argument("--max-parallel", type=int, default=5)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    jobs = [job for job in matrix(args.phase) if not complete(job)]
    for job in jobs:
        if job.parent is not None and not job.parent.is_file():
            raise FileNotFoundError(f"missing bridge parent: {job.parent}")
    if not args.execute:
        for job in jobs:
            print(" ".join(job.command()))
        return 0
    log_root = Path("outputs/stage4/logs")
    log_root.mkdir(parents=True, exist_ok=True)
    environment = os.environ.copy()
    environment.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
    )
    pending = jobs.copy()
    active: list[tuple[Job, subprocess.Popen[bytes], BufferedWriter]] = []
    failures: list[str] = []
    while pending or active:
        while pending and len(active) < args.max_parallel:
            job = pending.pop(0)
            log = (log_root / f"{job.run_name}.log").open("wb")
            process = subprocess.Popen(
                job.command(),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=environment,
            )
            active.append((job, process, log))
            print(f"started {job.run_name}", flush=True)
        time.sleep(1)
        for item in active.copy():
            job, process, log = item
            status = process.poll()
            if status is None:
                continue
            log.close()
            active.remove(item)
            print(f"finished {job.run_name}: {status}", flush=True)
            if status:
                failures.append(job.run_name)
    if failures:
        raise RuntimeError(f"Stage 4.1 jobs failed: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
