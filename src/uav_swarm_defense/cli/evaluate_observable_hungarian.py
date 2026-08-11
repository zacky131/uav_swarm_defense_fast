"""Evaluate centralized-observable Hungarian allocation with decentralized motion."""

from __future__ import annotations

import argparse
import csv
import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from uav_swarm_defense.allocation.hungarian_observable import (
    ObservableHungarianAllocator,
    ObservableHungarianConfig,
)
from uav_swarm_defense.allocation.observable_tracks import fuse_observable_tracks
from uav_swarm_defense.allocation.pairwise_score import PairwiseScoreNetwork
from uav_swarm_defense.allocation.projection import allocation_mask, hard_project
from uav_swarm_defense.allocation.reassignment import partial_repair
from uav_swarm_defense.allocation.sinkhorn import masked_sinkhorn
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.assignment_metrics import AssignmentMetrics
from uav_swarm_defense.hierarchy.target_low_level import (
    conditioned_actions,
    restore_target_policy,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    stage4_partition_role,
)

METHODS = {
    "h0",
    "hungarian_base",
    "hungarian_target",
    "static_hungarian",
    "periodic_hungarian",
    "switching_hungarian",
    "sinkhorn_target",
    "partial_sinkhorn_target",
}


def _mode(method: str, configured: ObservableHungarianConfig) -> ObservableHungarianConfig:
    if method == "static_hungarian":
        return replace(configured, mode="static")
    if method == "periodic_hungarian":
        return replace(configured, mode="periodic")
    if method == "switching_hungarian":
        return replace(configured, mode="hybrid")
    return configured


def _numeric_summary(rows: list[dict[str, Any]], method: str) -> dict[str, Any]:
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float, np.integer, np.floating)) and key != "episode_seed"
    ]
    return {
        "method": method,
        "episodes": len(rows),
        **{
            f"mean_{key}": float(np.mean([float(row[key]) for row in rows])) for key in numeric_keys
        },
    }


@torch.no_grad()
def _evaluate_method(
    method: str,
    checkpoint: str,
    environment: Any,
    seeds: list[int],
    allocation_config: ObservableHungarianConfig,
    device: torch.device,
    target_blend: float,
    option_interval: int,
    allocator_checkpoint: str | None,
    failure_count: int,
    failure_step: int,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    policy, payload = restore_target_policy(checkpoint, device)
    base, _ = restore_algorithm(
        payload["base_checkpoint"],
        device,
        environment,
        actor_only=True,
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    score_model = None
    sinkhorn_config = None
    if method in {"sinkhorn_target", "partial_sinkhorn_target"}:
        if allocator_checkpoint is None:
            raise ValueError("sinkhorn_target requires --allocator-checkpoint")
        allocator_payload = torch.load(
            allocator_checkpoint,
            map_location="cpu",
            weights_only=False,
        )
        schema = allocator_payload["model_schema"]
        score_model = PairwiseScoreNetwork(
            int(schema["defender_dim"]),
            int(schema["threat_dim"]),
            int(schema["hidden_size"]),
        )
        score_model.load_state_dict(allocator_payload["model_state_dict"])
        score_model.eval()
        sinkhorn_config = allocator_payload["sinkhorn_config"]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        allocator = ObservableHungarianAllocator(_mode(method, allocation_config))
        allocator.reset(environment.defenders.max_count)
        targets = np.full(environment.defenders.max_count, -1, np.int32)
        ages = np.zeros(environment.defenders.max_count, np.float32)
        changes = np.zeros(environment.defenders.max_count, np.float32)
        assignments = AssignmentMetrics()
        optimizer_seconds = 0.0
        fusion_seconds = 0.0
        allocation_calls = 0
        soft_hard_disagreement = 0.0
        duplicate_soft_preferences = 0
        episode_return = 0.0
        step = 0
        urgent = np.zeros(environment.attackers.max_count, bool)
        failure_targets: list[int] = []
        unaffected_reassignments = 0
        while env.agents:
            if failure_count and step == failure_step:
                failure_targets = targets[:failure_count].tolist()
                for defender in range(failure_count):
                    env.fail_defender(defender)
                observations = env.observe()
            active = env.active_defender_mask()
            if method != "h0" and step % option_interval == 0:
                started = time.perf_counter()
                state = fuse_observable_tracks(
                    observations,
                    env.possible_agents,
                    environment,
                    previous_assignment=targets,
                    assignment_age=ages,
                )
                fused = time.perf_counter()
                if score_model is None:
                    selected = allocator.select(state, step)
                else:
                    assert sinkhorn_config is not None
                    scores = score_model(state)
                    mask = allocation_mask(state)
                    soft = masked_sinkhorn(
                        scores,
                        mask,
                        environment.attackers.max_count,
                        temperature=float(sinkhorn_config["temperature"]),
                        iterations=int(sinkhorn_config["iterations"]),
                        log_domain=bool(sinkhorn_config["log_domain"]),
                    )
                    if method == "partial_sinkhorn_target" and step >= failure_step:
                        selected = partial_repair(
                            scores,
                            mask,
                            torch.from_numpy(targets.astype(np.int64)),
                            environment.attackers.max_count,
                        )
                    else:
                        selected = hard_project(
                            scores,
                            mask,
                            environment.attackers.max_count,
                            soft_assignment=soft,
                        )
                    soft_hard_disagreement += selected.soft_hard_disagreement
                    duplicate_soft_preferences += selected.duplicate_soft_preferences
                completed = time.perf_counter()
                new_targets = selected.targets.numpy().astype(np.int32)
                changed = new_targets != targets
                if failure_targets:
                    unaffected_reassignments += int(np.count_nonzero(changed[failure_count:]))
                ages = np.where(
                    changed,
                    0.0,
                    np.minimum(1.0, ages + option_interval / environment.simulation.max_steps),
                ).astype(np.float32)
                changes = np.where(
                    changed,
                    0.0,
                    np.minimum(1.0, changes + option_interval / environment.simulation.max_steps),
                ).astype(np.float32)
                targets = new_targets
                urgent = (
                    state.threats.valid_mask
                    & (state.threats.features[:, 4] >= allocation_config.urgency_override)
                ).numpy()
                fusion_seconds += fused - started
                optimizer_seconds += completed - fused
                allocation_calls += 1
            if method in {
                "hungarian_target",
                "sinkhorn_target",
                "partial_sinkhorn_target",
            }:
                commands, _ = conditioned_actions(
                    policy,
                    base.actor,
                    adapter,
                    observations,
                    env.possible_agents,
                    targets,
                    environment.defenders.max_count,
                    environment.attackers.max_count,
                    device,
                    ages,
                    changes,
                    target_blend,
                )
            else:
                flat = torch.from_numpy(
                    adapter.flatten_agents(observations, env.possible_agents)
                ).to(device)
                commands = base.actor.deterministic(flat).cpu().numpy().astype(np.float32)
                commands[~active] = 0.0
            observations, rewards, _, _, _ = env.step(
                {
                    agent: commands[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            episode_return += float(np.mean(list(rewards.values()))) if rewards else 0.0
            assignments.observe(
                targets,
                np.where(active, 1, 0).astype(np.int32),
                active,
                urgent,
                environment.simulation.dt,
            )
            step += 1
        row = env.get_metrics()
        row.update(assignments.to_dict(environment.simulation.dt))
        row.update(
            {
                "episode_seed": seed,
                "episode_return": episode_return,
                "allocation_calls": allocation_calls,
                "mean_track_fusion_latency_ms": 1000.0 * fusion_seconds / max(allocation_calls, 1),
                "mean_optimizer_latency_ms": 1000.0 * optimizer_seconds / max(allocation_calls, 1),
                "mean_soft_hard_disagreement": soft_hard_disagreement / max(allocation_calls, 1),
                "mean_duplicate_soft_preferences": duplicate_soft_preferences
                / max(allocation_calls, 1),
                "failure_count": failure_count,
                "failure_step": failure_step,
                "unaffected_defenders_reassigned": unaffected_reassignments,
                "failed_targets_recovered": sum(
                    target >= 0 and np.any(targets[failure_count:] == target)
                    for target in failure_targets
                ),
            }
        )
        rows.append(row)
    env.close()
    return rows, _numeric_summary(rows, method)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--allocation-config", required=True)
    parser.add_argument("--low-level-checkpoint", required=True)
    parser.add_argument("--allocator-checkpoint")
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["h0", "hungarian_base", "hungarian_target"],
    )
    parser.add_argument("--target-blend", type=float, default=1.0)
    parser.add_argument("--option-interval", type=int, default=10)
    parser.add_argument("--maximum-episodes", type=int)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--method-frozen", action="store_true")
    parser.add_argument("--failure-count", type=int, default=0)
    parser.add_argument("--failure-step", type=int, default=60)
    args = parser.parse_args()
    unknown = set(args.methods) - METHODS
    if unknown:
        raise ValueError(f"unknown methods: {sorted(unknown)}")
    if not 0.0 <= args.target_blend <= 1.0:
        raise ValueError("target blend must be within [0, 1]")
    if args.option_interval < 1:
        raise ValueError("option interval must be positive")
    role = stage4_partition_role(args.seed_file)
    if role in {"sealed_test", "ood_test"} and not args.method_frozen:
        raise ValueError("sealed/OOD evaluation requires an explicit frozen-method receipt")
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite Hungarian evaluation: {destination}")
    environment = load_config(args.env_config)
    if not 0 <= args.failure_count <= environment.defenders.max_count:
        raise ValueError("failure count exceeds defender capacity")
    values = yaml.safe_load(Path(args.allocation_config).read_text(encoding="utf-8"))
    allocation_config = ObservableHungarianConfig(**values)
    seeds = load_seed_file(args.seed_file)
    if args.maximum_episodes is not None:
        if args.maximum_episodes < 1:
            raise ValueError("maximum episodes must be positive")
        seeds = seeds[: args.maximum_episodes]
    device = select_device(args.device)
    summaries = []
    for method in args.methods:
        rows, summary = _evaluate_method(
            method,
            args.low_level_checkpoint,
            environment,
            seeds,
            allocation_config,
            device,
            args.target_blend,
            args.option_interval,
            args.allocator_checkpoint,
            args.failure_count,
            args.failure_step,
        )
        method_output = destination / method
        method_output.mkdir(parents=True)
        with (method_output / "episode_metrics.csv").open(
            "w",
            newline="",
            encoding="utf-8",
        ) as stream:
            writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        (method_output / "aggregate_metrics.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n",
            encoding="utf-8",
        )
        summaries.append(summary)
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    if role in {"sealed_test", "ood_test"}:
        (destination / "access_receipt.json").write_text(
            json.dumps(
                {
                    "partition_role": role,
                    "seed_file": Path(args.seed_file).as_posix(),
                    "methods": args.methods,
                    "method_frozen": True,
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
