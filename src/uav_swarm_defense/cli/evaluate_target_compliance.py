"""Evaluate a target-conditioned low-level policy on fixed external assignments."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.target_low_level import (
    conditioned_actions,
    observed_guidance_actions,
    restore_target_policy,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import load_seed_file


def _next_targets(
    env: UAVSwarmDefenseParallelEnv,
    previous: np.ndarray,
) -> np.ndarray:
    result = previous.copy()
    attackers = env._state.attackers
    for defender in range(env.config.defenders.max_count):
        old = int(result[defender])
        valid_old = (
            old >= 0 and attackers.active_mask[old] and env._last_sensing.visibility[defender, old]
        )
        if valid_old:
            continue
        visible = np.flatnonzero(attackers.active_mask & env._last_sensing.visibility[defender])
        if visible.size:
            # Prefer the farthest visible target to expose target identity.
            distances = np.linalg.norm(
                attackers.positions[visible] - env._state.defenders.positions[defender],
                axis=1,
            )
            result[defender] = int(visible[np.argmax(distances)])
        else:
            result[defender] = -1
    return result


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite compliance evaluation: {output}")
    environment = load_config(args.env_config)
    seeds = load_seed_file(args.seed_file)
    device = select_device(args.device)
    policy, payload = restore_target_policy(args.checkpoint, device)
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
        assignment_age = np.zeros(environment.defenders.max_count, np.float32)
        since_change = np.zeros_like(assignment_age)
        assigned_captures = 0
        wrong_captures = 0
        valid_steps = 0
        aligned = 0.0
        distance_start: dict[tuple[int, int], float] = {}
        distance_last: dict[tuple[int, int], float] = {}
        switch_action_changes: list[float] = []
        previous_actions = np.zeros((environment.defenders.max_count, 2), np.float32)
        switches = 0
        while env.agents:
            old_targets = targets.copy()
            targets = _next_targets(env, targets)
            changed = targets != old_targets
            normalized_step = 1.0 / max(environment.simulation.max_steps, 1)
            assignment_age = np.where(
                changed,
                0.0,
                np.minimum(1.0, assignment_age + normalized_step),
            )
            since_change = np.where(
                changed,
                0.0,
                np.minimum(1.0, since_change + normalized_step),
            )
            actions, context = conditioned_actions(
                policy,
                base.actor,
                adapter,
                observations,
                env.possible_agents,
                targets,
                environment.defenders.max_count,
                environment.attackers.max_count,
                device,
                assignment_age,
                since_change,
            )
            teacher = observed_guidance_actions(env, observations, targets)
            valid = context.target_valid.cpu().numpy()
            if np.any(valid):
                aligned += float(
                    np.mean(
                        1.0
                        - np.linalg.norm(actions[valid] - teacher[valid], axis=1)
                        / (2.0 * np.sqrt(2.0))
                    )
                )
                valid_steps += 1
            if np.any(changed & (targets >= 0)):
                switch_action_changes.extend(
                    np.linalg.norm(actions[changed] - previous_actions[changed], axis=1).tolist()
                )
                switches += int(np.count_nonzero(changed & (old_targets >= 0)))
            for defender, target in enumerate(targets):
                if target < 0 or not env._state.attackers.active_mask[target]:
                    continue
                key = (defender, int(target))
                distance = float(
                    np.linalg.norm(
                        env._state.attackers.positions[target]
                        - env._state.defenders.positions[defender]
                    )
                )
                distance_start.setdefault(key, distance)
                distance_last[key] = distance
            previous_targets = targets.copy()
            previous_actions = actions.copy()
            observations, _, _, _, infos = env.step(
                {agent: actions[index] for index, agent in enumerate(env.possible_agents)}
            )
            captured: set[int] = set()
            for defender, agent in enumerate(env.possible_agents):
                for attacker in infos[agent]["captured_attacker_ids"]:
                    if attacker in captured:
                        continue
                    captured.add(attacker)
                    if previous_targets[defender] == attacker:
                        assigned_captures += 1
                    else:
                        wrong_captures += 1
        metrics = env.get_metrics()
        reductions = [
            distance_start[key] - distance_last.get(key, distance_start[key])
            for key in distance_start
        ]
        metrics.update(
            {
                "episode_seed": seed,
                "assigned_target_interceptions": assigned_captures,
                "wrong_target_interceptions": wrong_captures,
                "assignment_compliance": assigned_captures
                / max(assigned_captures + wrong_captures, 1),
                "mean_assigned_target_distance_reduction": float(np.mean(reductions))
                if reductions
                else 0.0,
                "mean_action_alignment": aligned / max(valid_steps, 1),
                "assignment_switches": switches,
                "mean_target_switch_action_response": float(np.mean(switch_action_changes))
                if switch_action_changes
                else 0.0,
            }
        )
        rows.append(metrics)
    env.close()
    summary = {
        "episodes": len(rows),
        "mean_interception_rate": float(np.mean([row["interception_rate"] for row in rows])),
        "mean_assigned_target_interceptions": float(
            np.mean([row["assigned_target_interceptions"] for row in rows])
        ),
        "mean_wrong_target_interceptions": float(
            np.mean([row["wrong_target_interceptions"] for row in rows])
        ),
        "mean_assignment_compliance": float(
            np.mean([row["assignment_compliance"] for row in rows])
        ),
        "mean_assigned_target_distance_reduction": float(
            np.mean([row["mean_assigned_target_distance_reduction"] for row in rows])
        ),
        "mean_action_alignment": float(np.mean([row["mean_action_alignment"] for row in rows])),
        "mean_target_switch_action_response": float(
            np.mean([row["mean_target_switch_action_response"] for row in rows])
        ),
        "all_training_diagnostics_finite": bool(
            payload["training_metrics"]["all_diagnostics_finite"]
        ),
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
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
