"""Generate observable Hungarian joint-decision demonstrations."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from numpy.typing import NDArray

from uav_swarm_defense.allocation.hungarian_observable import (
    ObservableHungarianAllocator,
    ObservableHungarianConfig,
    observable_cost_matrix,
)
from uav_swarm_defense.allocation.matching_dataset import save_matching_dataset
from uav_swarm_defense.allocation.observable_tracks import fuse_observable_tracks
from uav_swarm_defense.allocation.projection import allocation_mask
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.hierarchy.target_low_level import observed_guidance_actions
from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    reject_stage4_test_partition,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--allocation-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--option-interval", type=int, default=10)
    args = parser.parse_args()
    reject_stage4_test_partition(args.seed_file, "matching dataset generator")
    if args.episodes < 1 or args.option_interval < 1:
        raise ValueError("episodes and option interval must be positive")
    environment = load_config(args.env_config)
    values = yaml.safe_load(Path(args.allocation_config).read_text(encoding="utf-8"))
    config = ObservableHungarianConfig(**values)
    seeds = load_seed_file(args.seed_file)
    env = UAVSwarmDefenseParallelEnv(environment)
    samples: list[dict[str, NDArray[Any] | int]] = []
    episode_lengths = []
    for episode in range(args.episodes):
        scenario_seed = seeds[episode % len(seeds)] + 100_000 * (episode // len(seeds))
        observations, _ = env.reset(seed=scenario_seed)
        allocator = ObservableHungarianAllocator(config)
        targets = np.full(environment.defenders.max_count, -1, np.int32)
        ages = np.zeros(environment.defenders.max_count, np.float32)
        step = 0
        decisions = 0
        while env.agents:
            if step % args.option_interval == 0:
                state = fuse_observable_tracks(
                    observations,
                    env.possible_agents,
                    environment,
                    previous_assignment=targets,
                    assignment_age=ages,
                )
                cost = observable_cost_matrix(state, config)
                mask = allocation_mask(state)
                scores = torch.full(mask.shape, -config.dummy_cost)
                scores[:, : environment.attackers.max_count] = -cost
                scores[~mask] = -1e9
                selected = allocator.select(state, step)
                new_targets = selected.targets.numpy().astype(np.int32)
                changed = new_targets != targets
                ages = np.where(changed, 0.0, ages + args.option_interval).astype(np.float32)
                targets = new_targets
                samples.append(
                    {
                        "defender_features": state.defenders.features.numpy(),
                        "defender_mask": state.defenders.active_mask.numpy(),
                        "communication_mask": state.defenders.communication_mask.numpy(),
                        "threat_features": state.threats.features.numpy(),
                        "threat_mask": state.threats.valid_mask.numpy(),
                        "source_mask": state.threats.source_mask.numpy(),
                        "previous_assignment": state.previous_assignment.numpy(),
                        "assignment_age": state.assignment_age.numpy(),
                        "teacher_scores": scores.numpy(),
                        "teacher_assignment": selected.matrix.numpy(),
                        "episode_index": episode,
                        "scenario_seed": scenario_seed,
                        "step": step,
                    }
                )
                decisions += 1
            commands = observed_guidance_actions(env, observations, targets)
            observations, _, _, _, _ = env.step(
                {agent: commands[index] for index, agent in enumerate(env.possible_agents)}
            )
            step += 1
        episode_lengths.append(decisions)
    env.close()
    manifest = save_matching_dataset(
        args.output,
        samples,
        {
            "episodes": args.episodes,
            "seed_file": Path(args.seed_file).as_posix(),
            "environment_config": environment.model_dump(mode="json"),
            "allocation_config": asdict(config),
            "option_interval": args.option_interval,
            "episode_disjoint_split": {
                "train_modulo": "episode_index % 5 != 0",
                "validation_modulo": "episode_index % 5 == 0",
            },
            "information_boundary": "observable tracks, communication, and assignment history only",
            "decisions_per_episode": {
                "minimum": min(episode_lengths),
                "maximum": max(episode_lengths),
                "mean": float(np.mean(episode_lengths)),
            },
        },
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
