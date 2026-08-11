"""Compare target-conditioned Hungarian teaching with the same unconditioned actor."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.assignment_metrics import AssignmentMetrics
from uav_swarm_defense.hierarchy.target_low_level import (
    conditioned_actions,
    observed_guidance_actions,
    restore_target_policy,
)
from uav_swarm_defense.hierarchy.teacher_assignment import (
    HungarianTeacherConfig,
    ObservableHungarianTeacher,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import load_seed_file


@torch.no_grad()
def _evaluate(
    checkpoint: str,
    environment: Any,
    seeds: list[int],
    teacher: ObservableHungarianTeacher,
    method: str,
    output: Path,
    device: torch.device,
    target_blend: float,
) -> dict[str, Any]:
    policy, payload = restore_target_policy(checkpoint, device)
    base, _ = restore_algorithm(
        payload["base_checkpoint"],
        device,
        environment,
        actor_only=True,
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    rows = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        targets = np.full(environment.defenders.max_count, -1, np.int32)
        dwell = np.zeros(environment.defenders.max_count, np.int32)
        ages = np.zeros(environment.defenders.max_count, np.float32)
        assignments = AssignmentMetrics()
        alignment_sum = 0.0
        alignment_samples = 0
        while env.agents:
            active = env.active_defender_mask()
            if method == "teacher":
                selected = teacher.select_targets(env, targets, dwell)
                changed = selected != targets
                dwell = np.where(changed, 0, dwell + 1).astype(np.int32)
                ages = np.where(
                    changed,
                    0.0,
                    np.minimum(
                        1.0,
                        ages + 1.0 / environment.simulation.max_steps,
                    ),
                )
                targets = selected
                commands, context = conditioned_actions(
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
                    target_blend,
                )
                guidance = observed_guidance_actions(env, observations, targets)
                valid = context.target_valid.cpu().numpy()
                if np.any(valid):
                    alignment_sum += float(
                        np.mean(
                            1.0
                            - np.linalg.norm(
                                commands[valid] - guidance[valid],
                                axis=1,
                            )
                            / (2.0 * np.sqrt(2.0))
                        )
                    )
                    alignment_samples += 1
            else:
                flat = torch.from_numpy(
                    adapter.flatten_agents(observations, env.possible_agents)
                ).to(device)
                commands = base.actor.deterministic(flat).cpu().numpy()
                commands[~active] = 0.0
                targets.fill(-1)
            observations, _, _, _, _ = env.step(
                {
                    agent: commands[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            urgent = env._state.attackers.active_mask & (
                env._state.attackers.positions[:, 0]
                <= 0.5 * (environment.arena.x_max + environment.arena.defense_line_x)
            )
            assignments.observe(
                targets,
                np.where(active, 1, 0).astype(np.int32),
                active,
                urgent,
                environment.simulation.dt,
            )
        row = env.get_metrics()
        row.update(assignments.to_dict(environment.simulation.dt))
        row["episode_seed"] = seed
        row["teacher_action_alignment"] = alignment_sum / max(
            alignment_samples,
            1,
        )
        rows.append(row)
    env.close()
    numeric_keys = [
        key
        for key, value in rows[0].items()
        if isinstance(value, (int, float, np.integer, np.floating)) and key != "episode_seed"
    ]
    summary = {
        "method": method,
        "episodes": len(rows),
        **{
            f"mean_{key}": float(np.mean([float(row[key]) for row in rows])) for key in numeric_keys
        },
    }
    output.mkdir(parents=True)
    with (output / "episode_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (output / "aggregate_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target-checkpoint", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--teacher-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--target-blend", type=float)
    args = parser.parse_args()
    destination = Path(args.output)
    if destination.exists():
        raise FileExistsError(f"refusing to overwrite teacher evaluation: {destination}")
    values = yaml.safe_load(Path(args.teacher_config).read_text(encoding="utf-8"))
    teacher_config = HungarianTeacherConfig(**values)
    teacher = ObservableHungarianTeacher(teacher_config)
    target_blend = teacher_config.target_blend if args.target_blend is None else args.target_blend
    if not 0.0 <= target_blend <= 1.0:
        raise ValueError("target blend must be within [0, 1]")
    environment = load_config(args.env_config)
    seeds = load_seed_file(args.seed_file)
    device = select_device(args.device)
    summaries = [
        _evaluate(
            args.target_checkpoint,
            environment,
            seeds,
            teacher,
            method,
            destination / method,
            device,
            target_blend,
        )
        for method in ("h0", "teacher")
    ]
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
