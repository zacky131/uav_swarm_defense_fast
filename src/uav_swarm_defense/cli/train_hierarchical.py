"""Train an explicit target/role option policy around a frozen graph controller."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from uav_swarm_defense.algorithms.hierarchical_ppo import (
    HierarchicalPPO,
    HierarchicalPPOConfig,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.assignment_metrics import AssignmentMetrics
from uav_swarm_defense.hierarchy.controller import (
    AssignmentConditionedController,
    local_target_masks,
    role_masks,
)
from uav_swarm_defense.hierarchy.option_buffer import OptionRolloutBuffer
from uav_swarm_defense.hierarchy.option_gae import discounted_option_reward
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import load_seed_file
from uav_swarm_defense.policies.assignment_policy import AssignmentPolicy
from uav_swarm_defense.version import __version__


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def _warmup(
    hierarchy: HierarchicalPPO,
    controller: AssignmentConditionedController,
    environment: Any,
    seeds: list[int],
    option_interval: int,
    epochs: int,
) -> dict[str, float]:
    """Behavior-clone a receding Hungarian teacher using local actor inputs."""
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    teacher = AssignmentPolicy()
    observations_rows: list[torch.Tensor] = []
    target_mask_rows: list[torch.Tensor] = []
    role_mask_rows: list[torch.Tensor] = []
    target_rows: list[torch.Tensor] = []
    role_rows: list[torch.Tensor] = []
    for seed in seeds:
        observations, _ = env.reset(seed=seed)
        while env.agents:
            flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
            masks = local_target_masks(observations, env.possible_agents)
            targets = teacher.select_targets(env)
            target_actions = np.where(
                targets >= 0,
                targets,
                environment.attackers.max_count,
            )
            # The teacher cannot label a target hidden from the decentralized actor.
            rows = np.arange(target_actions.size)
            valid = masks[rows, target_actions]
            target_actions = np.where(
                valid,
                target_actions,
                environment.attackers.max_count,
            )
            roles = np.where(env.active_defender_mask(), 1, 0).astype(np.int64)
            observations_rows.append(flat)
            target_mask_rows.append(torch.from_numpy(masks))
            role_mask_rows.append(torch.from_numpy(role_masks(env.active_defender_mask())))
            target_rows.append(torch.from_numpy(target_actions.astype(np.int64)))
            role_rows.append(torch.from_numpy(roles))
            for _ in range(option_interval):
                actions = controller.actions(env, observations, targets, roles)
                observations, _, _, _, _ = env.step(actions)
                if not env.agents:
                    break
    env.close()
    observations_tensor = torch.cat(observations_rows).to(hierarchy.device)
    target_masks_tensor = torch.cat(target_mask_rows).to(hierarchy.device)
    role_masks_tensor = torch.cat(role_mask_rows).to(hierarchy.device)
    targets_tensor = torch.cat(target_rows).to(hierarchy.device)
    roles_tensor = torch.cat(role_rows).to(hierarchy.device)
    loss_value = 0.0
    target_count = environment.attackers.max_count
    sample_weights = torch.where(
        targets_tensor < target_count,
        torch.full_like(targets_tensor, 5.0, dtype=torch.float32),
        torch.ones_like(targets_tensor, dtype=torch.float32),
    )
    for _ in range(epochs):
        log_probs, _entropy = hierarchy.actor.evaluate(
            observations_tensor,
            target_masks_tensor,
            role_masks_tensor,
            targets_tensor,
            roles_tensor,
        )
        loss = -(sample_weights * log_probs).sum() / sample_weights.sum()
        hierarchy.actor_optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            hierarchy.actor.parameters(),
            hierarchy.config.max_gradient_norm,
        )
        hierarchy.actor_optimizer.step()
        loss_value = float(loss.detach())
    return {
        "teacher_samples": float(observations_tensor.shape[0]),
        "final_behavior_clone_loss": loss_value,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-config", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--low-level-checkpoint", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--total-options", type=int)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run = Path("runs") / args.run_name
    if run.exists():
        raise FileExistsError(f"refusing to append to hierarchical run: {run}")
    learning_path = Path(args.learning_config)
    learning = yaml.safe_load(learning_path.read_text(encoding="utf-8"))
    environment = load_config(args.env_config)
    if environment.action.profile != "hierarchical":
        raise ValueError("hierarchical training requires the hierarchical action profile")
    device = select_device(args.device)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    low_checkpoint = Path(args.low_level_checkpoint)
    low_level, low_payload = restore_algorithm(
        low_checkpoint,
        device,
        actor_only=True,
    )
    controller = AssignmentConditionedController(low_level, device)
    ppo_values = {**learning["high_level_ppo"], "seed": args.seed}
    hierarchy = HierarchicalPPO(
        environment.defenders.max_count,
        environment.attackers.max_count,
        HierarchicalPPOConfig(**ppo_values),
        device,
    )
    development_seeds = load_seed_file("configs/evaluation/stage4_development_seeds.json")
    warmup_count = int(learning["hungarian_warmup_episodes"])
    warmup = _warmup(
        hierarchy,
        controller,
        environment,
        development_seeds[:warmup_count],
        int(learning["option_interval"]),
        int(learning["hungarian_warmup_epochs"]),
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    observations, _ = env.reset(seed=development_seeds[warmup_count])
    option_interval = int(learning["option_interval"])
    options_per_update = int(learning["options_per_update"])
    total_options = int(args.total_options or learning["total_options"])
    if total_options % options_per_update:
        raise ValueError("total options must be divisible by options per update")
    metrics = AssignmentMetrics()
    updates: list[dict[str, float]] = []
    completed_options = 0
    episode_index = warmup_count
    previous_targets = np.full(environment.defenders.max_count, -1, np.int32)
    while completed_options < total_options:
        buffer = OptionRolloutBuffer(
            options_per_update,
            1,
            environment.defenders.max_count,
            adapter.flat_dim,
            env.state().shape[0],
            environment.attackers.max_count + 1,
            4,
        )
        for _ in range(options_per_update):
            flat = adapter.flatten_agents(observations, env.possible_agents)
            state = env.state().astype(np.float32)
            active = env.active_defender_mask()
            target_mask = local_target_masks(observations, env.possible_agents)
            role_mask = role_masks(active)
            with torch.no_grad():
                selected = hierarchy.actor.act(
                    torch.from_numpy(flat).to(device),
                    torch.from_numpy(target_mask).to(device),
                    torch.from_numpy(role_mask).to(device),
                )
                values = hierarchy.values(
                    torch.from_numpy(state[None, :]),
                    environment.defenders.max_count,
                )[0]
            targets = selected.targets.cpu().numpy().astype(np.int32)
            roles = selected.roles.cpu().numpy().astype(np.int32)
            controller_targets = np.where(
                targets < environment.attackers.max_count,
                targets,
                -1,
            ).astype(np.int32)
            reward_steps: list[torch.Tensor] = []
            terminated = False
            truncated = False
            duration = 0
            for _step in range(option_interval):
                actions = controller.actions(
                    env,
                    observations,
                    controller_targets,
                    roles,
                )
                observations, rewards, terminations, truncations, _ = env.step(actions)
                team_reward = float(np.mean(list(rewards.values())))
                attackers = env._state.attackers
                urgent = attackers.active_mask & (
                    attackers.positions[:, 0]
                    <= 0.5 * (environment.arena.x_max + environment.arena.defense_line_x)
                )
                counts = np.bincount(
                    controller_targets[active & (controller_targets >= 0)],
                    minlength=environment.attackers.max_count,
                )
                duplicates = int(np.sum(np.maximum(counts - 1, 0)))
                unassigned = int(np.count_nonzero(urgent & (counts == 0)))
                switches = int(
                    np.count_nonzero(
                        active & (previous_targets >= 0) & (controller_targets != previous_targets)
                    )
                )
                shaping = learning["coordination_shaping"]
                shaped = (
                    team_reward
                    - float(shaping["duplicate_assignment"]) * duplicates
                    - float(shaping["unassigned_urgent_threat"]) * unassigned
                    - float(shaping["target_switch"]) * switches
                )
                reward_steps.append(
                    torch.full(
                        (environment.defenders.max_count,),
                        shaped,
                        dtype=torch.float32,
                    )
                )
                metrics.observe(
                    controller_targets,
                    roles,
                    active,
                    urgent,
                    environment.simulation.dt,
                )
                duration += 1
                terminated = any(terminations.values())
                truncated = any(truncations.values())
                if terminated or truncated:
                    break
            option_reward = discounted_option_reward(
                torch.stack(reward_steps),
                float(learning["gamma"]),
            )
            active_tensor = torch.from_numpy(active.astype(np.float32))[None, :]
            buffer.add(
                torch.from_numpy(flat)[None, :],
                torch.from_numpy(state)[None, :],
                torch.from_numpy(target_mask)[None, :],
                torch.from_numpy(role_mask)[None, :],
                selected.targets.cpu()[None, :],
                selected.roles.cpu()[None, :],
                selected.log_probs.cpu()[None, :],
                values.cpu()[None, :],
                option_reward[None, :],
                torch.full_like(active_tensor, float(terminated)),
                torch.full_like(active_tensor, float(truncated)),
                active_tensor,
                torch.full_like(active_tensor, float(duration)),
            )
            previous_targets = controller_targets.copy()
            completed_options += 1
            if terminated or truncated:
                episode_index += 1
                seed = development_seeds[episode_index % len(development_seeds)]
                observations, _ = env.reset(seed=seed)
                previous_targets.fill(-1)
        with torch.no_grad():
            final_values = hierarchy.values(
                torch.from_numpy(env.state().astype(np.float32)[None, :]),
                environment.defenders.max_count,
            )[0]
        buffer.finish(
            final_values.cpu()[None, :],
            float(learning["gamma"]),
            float(learning["gae_lambda"]),
            True,
        )
        update = hierarchy.update(buffer, len(updates))
        update["completed_options"] = float(completed_options)
        updates.append(update)
    env.close()
    payload = {
        **hierarchy.checkpoint(),
        "package_version": __version__,
        "run_name": args.run_name,
        "training_seed": args.seed,
        "completed_options": completed_options,
        "option_interval": option_interval,
        "low_level_checkpoint": low_checkpoint.as_posix(),
        "low_level_checkpoint_sha256": _sha256(low_checkpoint),
        "low_level_checkpoint_package_version": low_payload["package_version"],
        "environment_config": environment.model_dump(mode="json"),
        "learning_config": learning,
        "actor_information_boundary": "local structured observation masks only",
        "centralized_training_only": True,
        "deployment_allowed": True,
        "warmup": warmup,
        "assignment_metrics": metrics.to_dict(environment.simulation.dt),
        "updates": updates,
    }
    _save(run / "checkpoints" / "latest.pt", payload)
    _save(run / "checkpoints" / "best_mission.pt", payload)
    run.mkdir(parents=True, exist_ok=True)
    (run / "manifest.json").write_text(
        json.dumps(
            {
                key: value
                for key, value in payload.items()
                if key
                not in {
                    "high_level_actor_state_dict",
                    "high_level_critic_state_dict",
                    "high_level_actor_optimizer_state_dict",
                    "high_level_critic_optimizer_state_dict",
                }
            },
            indent=2,
            allow_nan=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )
    print(run / "checkpoints" / "best_mission.pt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
