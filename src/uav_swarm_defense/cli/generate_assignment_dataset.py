"""Generate deterministic Stage 4B Hungarian-teacher demonstrations."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter
from pathlib import Path

import numpy as np
import torch
import yaml

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.demonstrations import AssignmentDemonstrations
from uav_swarm_defense.hierarchy.target_low_level import (
    conditioned_actions,
    restore_target_policy,
)
from uav_swarm_defense.hierarchy.teacher_assignment import (
    HungarianTeacherConfig,
    ObservableHungarianTeacher,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    reject_stage4_test_partition,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--teacher-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--low-level-checkpoint", required=True)
    parser.add_argument("--option-interval", type=int, default=10)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    reject_stage4_test_partition(args.seed_file, "assignment dataset generator")
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite assignment dataset: {output}")
    environment = load_config(args.env_config)
    values = yaml.safe_load(Path(args.teacher_config).read_text(encoding="utf-8"))
    teacher_config = HungarianTeacherConfig(**values)
    teacher = ObservableHungarianTeacher(teacher_config)
    seeds = load_seed_file(args.seed_file)
    device = select_device(args.device)
    policy, payload = restore_target_policy(args.low_level_checkpoint, device)
    base, _ = restore_algorithm(
        payload["base_checkpoint"],
        device,
        environment,
        actor_only=True,
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    columns: dict[str, list[np.ndarray | int | float | str]] = {
        "observations": [],
        "target_masks": [],
        "teacher_targets": [],
        "previous_targets": [],
        "assignment_age": [],
        "teacher_costs": [],
        "episode_seeds": [],
        "scenario_ids": [],
        "defender_ids": [],
    }
    for episode_seed in seeds:
        observations, _ = env.reset(seed=episode_seed)
        targets = np.full(environment.defenders.max_count, -1, np.int32)
        dwell = np.zeros(environment.defenders.max_count, np.int32)
        ages = np.zeros(environment.defenders.max_count, np.float32)
        option_age = args.option_interval
        while env.agents:
            if option_age >= args.option_interval:
                previous = targets.copy()
                selected = teacher.select_targets(env, previous, dwell)
                changed = selected != previous
                dwell = np.where(changed, 0, dwell + 1).astype(np.int32)
                ages = np.where(
                    changed,
                    0.0,
                    np.minimum(
                        1.0,
                        ages + args.option_interval / environment.simulation.max_steps,
                    ),
                ).astype(np.float32)
                targets = selected
                flat = adapter.flatten_agents(observations, env.possible_agents)
                active_attackers = np.flatnonzero(
                    env._state.attackers.active_mask
                ).astype(np.int64)
                for defender in np.flatnonzero(env.active_defender_mask()):
                    visible = env._last_sensing.visibility[defender]
                    target_mask = np.zeros(
                        environment.attackers.max_count + 1,
                        bool,
                    )
                    target_mask[: environment.attackers.max_count] = (
                        visible & env._state.attackers.active_mask
                    )
                    target_mask[-1] = not np.any(target_mask[:-1])
                    costs = np.full(
                        environment.attackers.max_count + 1,
                        1e6,
                        np.float32,
                    )
                    if active_attackers.size:
                        costs[active_attackers] = teacher.cost_matrix(
                            env,
                            np.asarray([defender], np.int64),
                            active_attackers,
                            previous,
                        )[0].astype(np.float32)
                    costs[-1] = 0.0 if target_mask[-1] else 1e6
                    label = (
                        int(targets[defender])
                        if targets[defender] >= 0
                        else environment.attackers.max_count
                    )
                    columns["observations"].append(flat[defender])
                    columns["target_masks"].append(target_mask)
                    columns["teacher_targets"].append(label)
                    columns["previous_targets"].append(
                        int(previous[defender])
                        if previous[defender] >= 0
                        else environment.attackers.max_count
                    )
                    columns["assignment_age"].append(float(ages[defender]))
                    columns["teacher_costs"].append(costs)
                    columns["episode_seeds"].append(episode_seed)
                    columns["scenario_ids"].append(environment.scenario.name)
                    columns["defender_ids"].append(int(defender))
                option_age = 0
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
                ages,
                teacher_config.target_blend,
            )
            observations, _, _, _, _ = env.step(
                {
                    agent: commands[index]
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            option_age += 1
    env.close()
    dataset = AssignmentDemonstrations(
        observations=np.asarray(columns["observations"], np.float32),
        target_masks=np.asarray(columns["target_masks"], bool),
        teacher_targets=np.asarray(columns["teacher_targets"], np.int64),
        previous_targets=np.asarray(columns["previous_targets"], np.int64),
        assignment_age=np.asarray(columns["assignment_age"], np.float32),
        teacher_costs=np.asarray(columns["teacher_costs"], np.float32),
        episode_seeds=np.asarray(columns["episode_seeds"], np.int64),
        scenario_ids=np.asarray(columns["scenario_ids"], str),
        defender_ids=np.asarray(columns["defender_ids"], np.int64),
    )
    output.mkdir(parents=True)
    dataset_path = output / "dataset.npz"
    dataset.save(dataset_path)
    distribution = Counter(int(value) for value in dataset.teacher_targets)
    no_target = environment.attackers.max_count
    manifest = {
        "schema_version": "stage4b-assignment-v1",
        "generation_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
        ).strip(),
        "environment_config": args.env_config,
        "environment_config_sha256": _sha256(Path(args.env_config)),
        "teacher_config": args.teacher_config,
        "teacher_config_sha256": _sha256(Path(args.teacher_config)),
        "seed_file": args.seed_file,
        "seed_file_sha256": _sha256(Path(args.seed_file)),
        "episode_count": len(seeds),
        "decision_count": int(dataset.observations.shape[0]),
        "target_class_distribution": {
            str(key): value for key, value in sorted(distribution.items())
        },
        "no_target_frequency": distribution[no_target]
        / max(dataset.observations.shape[0], 1),
        "dataset_content_sha256": dataset.digest(),
        "npz_sha256": _sha256(dataset_path),
        "actor_input_fields": [
            "local_structured_observation",
            "valid_target_mask",
            "previous_assignment",
            "assignment_age",
        ],
        "hidden_global_actor_features": False,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
