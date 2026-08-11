"""Benchmark actor latency, memory, throughput, and relation counts by population."""

from __future__ import annotations

import argparse
import json
import resource
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    POPULATIONS,
    hardware_metadata,
    require_freeze_manifest,
    require_frozen_checkpoint,
    require_mixed_checkpoint_protocol,
    sha256_file,
    write_json,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.evaluation.inference_benchmark import latency_distribution
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def _parameter_bytes(module: torch.nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in module.parameters())


def _rollout_throughput(
    actor: torch.nn.Module,
    config_path: str,
    device: torch.device,
    transitions: int,
) -> float:
    config = load_config(config_path)
    env = UAVSwarmDefenseParallelEnv(config)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    observations, _ = env.reset(seed=9100)
    completed = 0
    start = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    end = torch.cuda.Event(enable_timing=True) if device.type == "cuda" else None
    import time

    wall_start = time.perf_counter()
    if start is not None:
        start.record()
    with torch.no_grad():
        while completed < transitions:
            flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents)).to(
                device
            )
            actions = actor.deterministic(flat).cpu().numpy()
            actions[~env.active_defender_mask()] = 0.0
            observations, _, terminated, truncated, _ = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            completed += 1
            if all(terminated.values()) or all(truncated.values()):
                observations, _ = env.reset(seed=9100 + completed)
    if end is not None:
        end.record()
        torch.cuda.synchronize(device)
    duration = time.perf_counter() - wall_start
    env.close()
    return completed / max(duration, 1e-12)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--method", required=True)
    parser.add_argument("--condition", choices=("fixed", "mixed"), required=True)
    parser.add_argument("--training-seed", type=int, choices=range(5), required=True)
    parser.add_argument("--iterations", type=int, default=200)
    parser.add_argument("--rollout-transitions", type=int, default=500)
    parser.add_argument("--actor-top-k", type=int, default=2)
    parser.add_argument("--freeze-manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    require_freeze_manifest(args.freeze_manifest)
    checkpoint_hash = sha256_file(args.checkpoint)
    require_mixed_checkpoint_protocol(args.checkpoint, args.condition)
    require_frozen_checkpoint(
        args.freeze_manifest,
        args.condition,
        args.method,
        args.training_seed,
        checkpoint_hash,
    )
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite benchmark: {output}")

    torch.set_num_threads(1)
    rows: list[dict[str, Any]] = []
    for population_name, config_path in POPULATIONS.items():
        config = load_config(config_path)
        env = UAVSwarmDefenseParallelEnv(config)
        observations, _ = env.reset(seed=9100)
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        sample = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
        env.close()
        defenders = config.defenders.initial_active_count
        attackers = config.attackers.episode_total
        candidate_relations = defenders * (defenders - 1 + attackers)
        top_k = None if args.actor_top_k == 0 else args.actor_top_k
        retained_relations = (
            candidate_relations
            if top_k is None
            else defenders * (min(top_k, defenders - 1) + min(top_k, attackers))
        )
        row: dict[str, Any] = {
            "method": args.method,
            "condition": args.condition,
            "training_seed": args.training_seed,
            "population": population_name,
            "defenders": defenders,
            "attackers": attackers,
            "actor_top_k": args.actor_top_k,
            "maximum_candidate_relations": candidate_relations,
            "maximum_retained_relations": retained_relations,
            "maximum_retained_relations_per_defender": retained_relations / defenders,
            "devices": {},
        }
        devices = [torch.device("cpu")]
        if torch.cuda.is_available():
            devices.append(torch.device("cuda"))
        for device in devices:
            algorithm, _ = restore_algorithm(args.checkpoint, device, config, actor_only=True)
            encoder = getattr(algorithm.actor, "encoder", None)
            if encoder is not None and hasattr(encoder, "top_k"):
                encoder.top_k = top_k
            elif args.actor_top_k != 2:
                raise ValueError("top-k ablation requires a relation actor")
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)

            device_sample = sample.to(device)

            def batch_one(
                actor: Any = algorithm.actor, inputs: torch.Tensor = device_sample
            ) -> torch.Tensor:
                return actor.deterministic(inputs[:1])

            def full_team(
                actor: Any = algorithm.actor,
                inputs: torch.Tensor = device_sample,
                count: int = defenders,
            ) -> torch.Tensor:
                return actor.deterministic(inputs[:count])

            with torch.no_grad():
                batch_one_latency = latency_distribution(
                    batch_one, device, iterations=args.iterations
                )
                full_team_latency = latency_distribution(
                    full_team, device, iterations=args.iterations
                )
            memory = {
                "process_peak_resident_memory_bytes": int(
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
                ),
                "actor_parameter_bytes": _parameter_bytes(algorithm.actor),
                "critic_parameter_bytes": _parameter_bytes(algorithm.critic),
                "cuda_peak_allocated_bytes": (
                    int(torch.cuda.max_memory_allocated(device)) if device.type == "cuda" else 0
                ),
            }
            row["devices"][str(device)] = {
                "batch_1": batch_one_latency,
                "full_team": {
                    **full_team_latency,
                    "amortized_p50_seconds_per_agent": (
                        full_team_latency["p50_total_batch_latency_seconds"] / defenders
                    ),
                },
                "rollout_throughput_transitions_per_second": _rollout_throughput(
                    algorithm.actor,
                    config_path,
                    device,
                    args.rollout_transitions,
                ),
                "memory": memory,
            }
            row["actor_parameter_count"] = sum(
                parameter.numel() for parameter in algorithm.actor.parameters()
            )
            row["critic_parameter_count"] = sum(
                parameter.numel() for parameter in algorithm.critic.parameters()
            )
        rows.append(row)

    write_json(
        output,
        {
            "metadata": {
                **hardware_metadata(),
                "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
                "checkpoint": str(Path(args.checkpoint).resolve()),
                "checkpoint_sha256": checkpoint_hash,
                "iterations": args.iterations,
                "rollout_transitions": args.rollout_transitions,
                "latency_semantics": (
                    "full-team is total batch latency; amortized values divide by active agents"
                ),
                "relation_count_semantics": (
                    "population upper bound with all active attackers observed; masked runtime "
                    "counts can be lower"
                ),
            },
            "rows": rows,
        },
    )
    print(json.dumps({"output": str(output), "rows": len(rows)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
