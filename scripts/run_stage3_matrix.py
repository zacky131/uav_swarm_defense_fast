#!/usr/bin/env python
"""Execute reproducible Stage 3 bridge/final matrices with bounded parallelism."""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from dataclasses import dataclass, replace
from io import BufferedWriter
from pathlib import Path


@dataclass(frozen=True)
class Job:
    config: str
    environment: str
    run_name: str
    seed: int
    steps: int
    parent: str | None = None
    resume: str | None = None

    def command(self, *, monitor: bool = False) -> list[str]:
        result = [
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
            self.environment,
            "--run-name",
            self.run_name,
            "--seed",
            str(self.seed),
            "--total-steps",
            str(self.steps),
        ]
        if self.resume is not None:
            result.extend(["--resume", self.resume])
        elif self.parent is not None:
            result.extend(
                [
                    "--initialize-from",
                    self.parent,
                    "--transfer-mode",
                    "actor_and_critic",
                ]
            )
        if monitor:
            result.extend(["--tensorboard", "--plot-training"])
        return result


CONFIGS = {
    "deepsets": "configs/learning/stage3_deepsets.yaml",
    "relation_distance": "configs/learning/stage3_relation_distance.yaml",
    "reachability": "configs/learning/stage3_reachability_graph.yaml",
    "reachability_topk": "configs/learning/stage3_reachability_topk.yaml",
    "flat_graph_critic": "configs/learning/stage3_flat_graph_critic.yaml",
    "reachability_graph_critic": ("configs/learning/stage3_reachability_graph_critic.yaml"),
}
BRIDGE = "configs/stage2/fixed_layout_mixed_curriculum.yaml"
FINAL = "configs/stage2/fixed_team_multi_wave.yaml"


def bridge_name(method: str, seed: int) -> str:
    if seed == 0 and method in {"deepsets", "relation_distance", "reachability"}:
        return f"stage3_p1_{method}_phaseb_seed0"
    return f"stage3_{method}_phaseb_seed{seed}"


def _is_complete(run_name: str, expected_steps: int) -> bool:
    run = Path("runs", run_name)
    if not run.exists():
        return False
    required = (
        run / "manifest.json",
        run / "evaluation_metrics.csv",
        run / "checkpoints/best_mission.pt",
        run / "checkpoints/latest.pt",
    )
    metrics = run / "training_metrics.csv"
    if not metrics.is_file() or not all(path.is_file() for path in required):
        raise RuntimeError(
            f"refusing to reuse incomplete run directory {run}; move it aside before restarting"
        )
    lines = metrics.read_text(encoding="utf-8").splitlines()
    if len(lines) < 2 or int(lines[-1].split(",", maxsplit=1)[0]) != expected_steps:
        raise RuntimeError(f"refusing to reuse {run}: expected exactly {expected_steps} steps")
    return True


def _resumable(job: Job) -> Job:
    run = Path("runs", job.run_name)
    latest = run / "checkpoints/latest.pt"
    required = (
        run / "manifest.json",
        run / "resolved_learning_config.yaml",
        run / "resolved_environment_config.yaml",
        run / "observation_layout.json",
        run / "training_metrics.csv",
        latest,
    )
    missing = [path for path in required if not path.is_file()]
    if missing:
        raise RuntimeError(
            f"cannot resume incomplete run {run}; required artifacts are missing: {missing}"
        )
    lines = (run / "training_metrics.csv").read_text(encoding="utf-8").splitlines()
    if len(lines) < 2:
        raise RuntimeError(f"cannot resume {run}: training metrics contain no updates")
    last_step = int(lines[-1].split(",", maxsplit=1)[0])
    if last_step >= job.steps:
        raise RuntimeError(
            f"cannot resume {run}: last logged step {last_step} is not below {job.steps}"
        )
    return replace(job, resume=str(latest))


def _pending(jobs: list[Job], *, resume_incomplete: bool = False) -> list[Job]:
    result: list[Job] = []
    for job in jobs:
        try:
            if _is_complete(job.run_name, job.steps):
                continue
        except RuntimeError:
            if not resume_incomplete:
                raise
            result.append(_resumable(job))
            continue
        if job.parent is not None and not Path(job.parent).is_file():
            raise FileNotFoundError(f"transfer parent does not exist: {job.parent}")
        result.append(job)
    return result


def jobs_for_phase(phase: str, *, resume_incomplete: bool = False) -> list[Job]:
    if phase == "retained_bridge":
        methods = ("deepsets", "relation_distance", "reachability", "reachability_topk")
        return _pending(
            [
                Job(CONFIGS[method], BRIDGE, bridge_name(method, seed), seed, 200_000)
                for seed in range(5)
                for method in methods
            ],
            resume_incomplete=resume_incomplete,
        )
    if phase == "primary_final":
        methods = ("deepsets", "relation_distance", "reachability", "reachability_topk")
        return _pending(
            [
                Job(
                    CONFIGS[method],
                    FINAL,
                    f"stage3_{method}_final_seed{seed}",
                    seed,
                    500_000,
                    f"runs/{bridge_name(method, seed)}/checkpoints/best_mission.pt",
                )
                for seed in range(5)
                for method in methods
            ],
            resume_incomplete=resume_incomplete,
        )
    if phase == "critic_bridge":
        methods = ("flat_graph_critic", "reachability_graph_critic")
        return _pending(
            [
                Job(CONFIGS[method], BRIDGE, bridge_name(method, seed), seed, 200_000)
                for seed in range(3)
                for method in methods
            ],
            resume_incomplete=resume_incomplete,
        )
    if phase == "critic_final":
        methods = ("flat_graph_critic", "reachability_graph_critic")
        return _pending(
            [
                Job(
                    CONFIGS[method],
                    FINAL,
                    f"stage3_{method}_final_seed{seed}",
                    seed,
                    500_000,
                    f"runs/{bridge_name(method, seed)}/checkpoints/best_mission.pt",
                )
                for seed in range(3)
                for method in methods
            ],
            resume_incomplete=resume_incomplete,
        )
    raise ValueError(phase)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "phase",
        choices=(
            "retained_bridge",
            "primary_final",
            "critic_bridge",
            "critic_final",
        ),
    )
    parser.add_argument("--max-parallel", type=int, default=5)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument(
        "--monitor",
        action="store_true",
        help="enable TensorBoard events and end-of-run dashboards",
    )
    parser.add_argument(
        "--resume-incomplete",
        action="store_true",
        help="resume structurally valid partial runs from checkpoints/latest.pt",
    )
    args = parser.parse_args()
    jobs = jobs_for_phase(args.phase, resume_incomplete=args.resume_incomplete)
    if not args.execute:
        for job in jobs:
            print(" ".join(job.command(monitor=args.monitor)))
        return 0
    log_root = Path("outputs/stage3/logs")
    log_root.mkdir(parents=True, exist_ok=True)
    active: list[tuple[Job, subprocess.Popen[bytes], BufferedWriter]] = []
    pending = jobs.copy()
    failures: list[str] = []
    child_environment = os.environ.copy()
    child_environment["OMP_NUM_THREADS"] = "1"
    child_environment["MKL_NUM_THREADS"] = "1"
    child_environment["OPENBLAS_NUM_THREADS"] = "1"
    while pending or active:
        while pending and len(active) < args.max_parallel:
            job = pending.pop(0)
            log = (log_root / f"{job.run_name}.log").open("wb")
            process = subprocess.Popen(
                job.command(monitor=args.monitor),
                stdout=log,
                stderr=subprocess.STDOUT,
                env=child_environment,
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
        raise RuntimeError(f"Stage 3 jobs failed: {failures}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
