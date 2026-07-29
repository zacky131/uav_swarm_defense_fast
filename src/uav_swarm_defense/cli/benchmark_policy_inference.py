"""Benchmark synchronized CPU/CUDA actor latency at deployment-relevant batches."""

from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from typing import Any

import torch

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.evaluation.inference_benchmark import (
    benchmark_actor_batches,
    benchmark_critic_batches,
)
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument(
        "--cpu-threads",
        type=int,
        default=1,
        help="intra-op CPU threads; fixed to one by default for reproducibility",
    )
    parser.add_argument("--output")
    parser.add_argument(
        "--actor-top-k",
        type=int,
        help="relation-actor edge override; use 0 for full",
    )
    args = parser.parse_args()
    if args.cpu_threads <= 0:
        parser.error("--cpu-threads must be positive")
    torch.set_num_threads(args.cpu_threads)
    torch.set_num_interop_threads(1)
    metadata = load_checkpoint(args.checkpoint)
    environment = EnvironmentConfig.model_validate(metadata["environment_config"])
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=0)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    sample = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
    sample_state = torch.from_numpy(env.state())
    env.close()
    devices = [torch.device("cpu")]
    if torch.cuda.is_available():
        devices.append(torch.device("cuda"))
    result: dict[str, Any] = {
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "actor_top_k_override": args.actor_top_k,
        "cpu_intraop_threads": torch.get_num_threads(),
        "cpu_interop_threads": torch.get_num_interop_threads(),
        "devices": {},
    }
    for device in devices:
        algorithm, _ = restore_algorithm(args.checkpoint, device)
        if args.actor_top_k is not None:
            encoder = getattr(algorithm.actor, "encoder", None)
            if encoder is None or not hasattr(encoder, "top_k"):
                raise ValueError("actor top-k override requires a relation actor")
            encoder.top_k = args.actor_top_k if args.actor_top_k > 0 else None
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        result["devices"][str(device)] = {
            "actor": benchmark_actor_batches(
                algorithm.actor,
                sample,
                device,
                iterations=args.iterations,
            ),
            "critic": benchmark_critic_batches(
                algorithm,
                sample,
                sample_state,
                adapter.layout.ego_dim,
                device,
                iterations=args.iterations,
            ),
        }
        peak_rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        result["devices"][str(device)]["memory"] = {
            "process_peak_resident_memory_bytes": int(peak_rss_kib * 1024),
            "model_parameter_bytes": int(
                sum(
                    parameter.numel() * parameter.element_size()
                    for module in (algorithm.actor, algorithm.critic)
                    for parameter in module.parameters()
                )
            ),
            "cuda_peak_allocated_bytes": (
                int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
            ),
        }
    if args.output:
        destination = Path(args.output)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
