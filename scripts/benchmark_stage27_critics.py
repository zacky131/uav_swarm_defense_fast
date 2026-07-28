#!/usr/bin/env python
"""Benchmark Stage 2.7 actor/critic inference and recorded training throughput."""

from __future__ import annotations

import csv
import json
import resource
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor

from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.learning.device import select_device


def _latency(operation: Callable[[], Tensor], device: torch.device, iterations: int = 500) -> float:
    for _ in range(25):
        operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = time.perf_counter()
    for _ in range(iterations):
        operation()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - start) / iterations


def _training_means(run: Path) -> dict[str, float]:
    with (run / "training_metrics.csv").open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    return {
        "rollout_environment_steps_per_second": float(
            np.mean([float(row["throughput_env_steps_per_second"]) for row in rows])
        ),
        "ppo_updates_per_second": float(
            np.mean([float(row["ppo_updates_per_second"]) for row in rows])
        ),
        "peak_logged_gpu_memory_bytes": float(max(float(row["gpu_memory_bytes"]) for row in rows)),
    }


def main() -> int:
    """Measure comparable batch inference on the selected CUDA device."""
    device = select_device("auto")
    checkpoints = {
        "ippo_local": Path("runs/stage27_ippo_fixed_phaseb_full_seed0/checkpoints/best_mission.pt"),
        "m1_agent_conditioned": Path(
            "runs/stage27_mappo_m1_bridge_seed0/checkpoints/best_mission.pt"
        ),
        "m2_team_value_selected": Path(
            "runs/stage27_mappo_m2_bridge_seed0/checkpoints/best_mission.pt"
        ),
    }
    result: dict[str, Any] = {"device": str(device), "batch_agents": 1024, "models": {}}
    for name, checkpoint_path in checkpoints.items():
        algorithm, checkpoint = restore_algorithm(checkpoint_path, device)
        layout = checkpoint["observation_layout"]
        observation_dim = int(layout["flat_dim"])
        ego_dim = int(layout["ego_dim"])
        environment = checkpoint["environment_config"]
        agents = int(environment["defenders"]["max_count"])
        state_dim = (
            int(environment["defenders"]["max_count"]) * 10
            + int(environment["attackers"]["max_count"]) * 10
            + 8
        )
        environments = 1024 // agents
        observations = torch.randn(environments, agents, observation_dim, device=device)
        states = torch.randn(environments, state_dim, device=device)
        ego = observations[..., :ego_dim]
        actor_inputs = observations.reshape(-1, observation_dim)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        with torch.no_grad():
            actor_seconds = _latency(
                lambda model=algorithm.actor, inputs=actor_inputs: model.deterministic(inputs),
                device,
            )
            critic_seconds = _latency(
                lambda model=algorithm, obs=observations, state=states, local=ego: model.values(
                    obs, state, local
                ),
                device,
            )
        run = checkpoint_path.parent.parent
        result["models"][name] = {
            "algorithm": checkpoint["algorithm"],
            "critic_variant": checkpoint["learning_config"].get(
                "critic_variant", "agent_conditioned"
            ),
            "actor_parameters": sum(
                parameter.numel() for parameter in algorithm.actor.parameters()
            ),
            "critic_parameters": sum(
                parameter.numel() for parameter in algorithm.critic.parameters()
            ),
            "actor_batch_latency_seconds": actor_seconds,
            "actor_latency_microseconds_per_agent": actor_seconds / 1024 * 1e6,
            "critic_batch_latency_seconds": critic_seconds,
            "critic_latency_microseconds_per_agent": critic_seconds / 1024 * 1e6,
            "benchmark_peak_gpu_memory_bytes": (
                torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0
            ),
            "process_peak_rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
            **_training_means(run),
        }
    destination = Path("outputs/stage27/performance_benchmark.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
