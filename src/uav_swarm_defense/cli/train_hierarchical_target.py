"""Train Stage 4B target-only option PPO with a frozen or retained motion policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from uav_swarm_defense.algorithms.hierarchical_target_ppo import (
    HierarchicalTargetPPO,
    TargetPPOConfig,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.assignment_context import build_assignment_context
from uav_swarm_defense.hierarchy.behavior_cloning import restore_behavior_clone
from uav_swarm_defense.hierarchy.compliance_metrics import (
    duplicate_assignment_count,
    invalid_assignment_count,
    urgent_unassigned_count,
)
from uav_swarm_defense.hierarchy.joint_controller import (
    ComplianceRetention,
    low_level_learning_rate,
)
from uav_swarm_defense.hierarchy.option_buffer import TargetOptionRolloutBuffer
from uav_swarm_defense.hierarchy.target_low_level import (
    conditioned_actions,
    observed_guidance_actions,
    restore_target_policy,
)
from uav_swarm_defense.hierarchy.teacher_assignment import (
    HungarianTeacherConfig,
    ObservableHungarianTeacher,
)
from uav_swarm_defense.hierarchy.teacher_mixing import (
    enforce_minimum_dwell,
    mix_teacher_targets,
    target_curriculum_masks,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def _teacher_probability(config: dict[str, Any], update: int) -> float:
    start = float(config["teacher_probability_start"])
    end = float(config["teacher_probability_end"])
    updates = max(int(config["updates"]) - 1, 1)
    fraction = min(update / updates, 1.0)
    return start + fraction * (end - start)


def _entropy_coefficient(config: dict[str, Any], update: int) -> float:
    start = float(config["entropy_coefficient_start"])
    end = float(config["entropy_coefficient_end"])
    updates = max(int(config["updates"]) - 1, 1)
    fraction = min(update / updates, 1.0)
    return start + fraction * (end - start)


def _urgent_attackers(env: UAVSwarmDefenseParallelEnv) -> np.ndarray:
    threshold = 0.5 * (env.config.arena.x_max + env.config.arena.defense_line_x)
    return env._state.attackers.active_mask & (env._state.attackers.positions[:, 0] <= threshold)


def _shaping_reward(
    config: dict[str, Any],
    targets: np.ndarray,
    previous: np.ndarray,
    masks: np.ndarray,
    active: np.ndarray,
    urgent: np.ndarray,
    no_target: int,
) -> tuple[float, dict[str, int]]:
    duplicates = duplicate_assignment_count(targets, active, no_target)
    unassigned = urgent_unassigned_count(targets, urgent, active, no_target)
    invalid = invalid_assignment_count(targets, masks, active)
    switches = int(np.count_nonzero(active & (targets != previous)))
    visible_threat = masks[:, :-1].any(axis=-1)
    idle = int(np.count_nonzero(active & visible_threat & (targets == no_target)))
    valid_assignments = int(np.count_nonzero(active & (targets != no_target)))
    diagnostics = {
        "duplicate_assignments": duplicates,
        "urgent_unassigned": unassigned,
        "invalid_assignments": invalid,
        "switches": switches,
        "idle_with_threat": idle,
        "valid_assignments": valid_assignments,
    }
    if not bool(config["coordination_shaping"]):
        return 0.0, diagnostics
    reward = (
        -float(config["duplicate_penalty"]) * duplicates
        - float(config["urgent_unassigned_penalty"]) * unassigned
        - float(config["switch_penalty"]) * switches
        - float(config["idle_with_threat_penalty"]) * idle
        + float(config["valid_assignment_bonus"]) * valid_assignments
    )
    return float(reward), diagnostics


def _load_configuration(path: str, seed: int) -> tuple[dict[str, Any], TargetPPOConfig]:
    values: dict[str, Any] = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    ppo_values = dict(values.pop("ppo"))
    ppo_values["seed"] = seed
    return values, TargetPPOConfig(**ppo_values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-config", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--low-level-checkpoint")
    parser.add_argument("--target-checkpoint")
    parser.add_argument("--initialize-from")
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--freeze-low-level", action="store_true")
    parser.add_argument("--low-level-lr-ratio", type=float, default=0.1)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    run_directory = Path("runs") / args.run_name
    if run_directory.exists():
        raise FileExistsError(f"refusing to overwrite run directory: {run_directory}")
    if args.freeze_low_level and args.initialize_from:
        raise ValueError("frozen training must initialize from behavior cloning")
    if not args.freeze_low_level and not args.initialize_from:
        raise ValueError("joint fine-tuning requires --initialize-from")
    values, ppo_config = _load_configuration(args.learning_config, args.seed)
    environment = load_config(args.env_config)
    device = select_device(args.device)
    algorithm = HierarchicalTargetPPO(
        environment.defenders.max_count,
        environment.attackers.max_count,
        ppo_config,
        device,
    )
    if args.initialize_from:
        initial_payload = torch.load(
            args.initialize_from,
            map_location=device,
            weights_only=False,
        )
        algorithm.load_checkpoint(initial_payload)
        low_level_checkpoint = str(initial_payload["low_level_checkpoint"])
        target_initialization = args.initialize_from
    else:
        if not args.low_level_checkpoint or not args.target_checkpoint:
            raise ValueError("frozen training needs low-level and target checkpoints")
        initial_actor, initial_payload = restore_behavior_clone(
            args.target_checkpoint,
            device,
        )
        algorithm.actor.load_state_dict(initial_actor.state_dict())
        low_level_checkpoint = args.low_level_checkpoint
        target_initialization = args.target_checkpoint
    low_level, low_payload = restore_target_policy(low_level_checkpoint, device)
    base, _ = restore_algorithm(
        low_payload["base_checkpoint"],
        device,
        environment,
        actor_only=True,
    )
    low_level_optimizer: torch.optim.Optimizer | None = None
    retention: ComplianceRetention | None = None
    if not args.freeze_low_level:
        low_level.train()
        retention = ComplianceRetention(low_level)
        low_level_optimizer = torch.optim.Adam(
            low_level.parameters(),
            lr=low_level_learning_rate(
                ppo_config.actor_learning_rate,
                args.low_level_lr_ratio,
            ),
        )
    teacher_values = yaml.safe_load(
        Path("configs/hierarchy/hungarian_teacher.yaml").read_text(encoding="utf-8")
    )
    teacher = ObservableHungarianTeacher(HungarianTeacherConfig(**teacher_values))
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=900_000 + 10_000 * args.seed)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    agents = env.possible_agents
    count = environment.defenders.max_count
    no_target = environment.attackers.max_count
    previous = np.full(count, no_target, np.int32)
    dwell = np.zeros(count, np.int32)
    ages = np.zeros(count, np.float32)
    episode_index = 0
    episode_metrics: list[dict[str, Any]] = []
    history: list[dict[str, float]] = []
    for update in range(int(values["updates"])):
        buffer = TargetOptionRolloutBuffer(
            int(values["rollout_options"]),
            count,
            adapter.flat_dim,
            no_target + 1,
        )
        counters = {
            "duplicate_assignments": 0,
            "urgent_unassigned": 0,
            "invalid_assignments": 0,
            "switches": 0,
            "idle_with_threat": 0,
            "valid_assignments": 0,
            "no_target": 0,
            "active_decisions": 0,
            "teacher_decisions": 0,
        }
        joint_batch: (
            tuple[
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
                torch.Tensor,
            ]
            | None
        ) = None
        for _ in range(int(values["rollout_options"])):
            flat_numpy = adapter.flatten_agents(observations, agents)
            flat = torch.from_numpy(flat_numpy).to(device)
            active = env.active_defender_mask()
            visible = np.stack(
                [np.asarray(observations[agent]["attacker_mask"], bool) for agent in agents]
            )
            masks = target_curriculum_masks(
                visible,
                active,
                allow_no_target_with_visible=update >= int(values["no_target_curriculum_updates"]),
            )
            lock = (
                active
                & (dwell < int(values["minimum_dwell_steps"]))
                & (previous >= 0)
                & (previous < no_target)
                & masks[np.arange(count), previous.clip(0, no_target)]
            )
            masks[lock] = False
            masks[np.flatnonzero(lock), previous[lock]] = True
            mask_tensor = torch.from_numpy(masks).to(device)
            previous_tensor = torch.from_numpy(previous.astype(np.int64)).to(device)
            age_tensor = torch.from_numpy(ages).to(device)
            with torch.no_grad():
                policy_targets, _, entropy = algorithm.actor.act(
                    flat,
                    mask_tensor,
                    previous_tensor,
                    age_tensor,
                )
                values_at_start = algorithm.critic(
                    flat,
                    previous_tensor,
                    age_tensor,
                )
            teacher_targets = teacher.select_targets(
                env,
                np.where(previous == no_target, -1, previous).astype(np.int32),
                dwell,
            )
            teacher_targets = np.where(
                teacher_targets >= 0,
                teacher_targets,
                no_target,
            ).astype(np.int32)
            selected, provenance = mix_teacher_targets(
                policy_targets.cpu().numpy(),
                teacher_targets,
                _teacher_probability(values, update),
                rng,
                active,
            )
            selected, selected_dwell = enforce_minimum_dwell(
                selected,
                previous,
                dwell,
                masks,
                int(values["minimum_dwell_steps"]),
            )
            selected_tensor = torch.from_numpy(selected.astype(np.int64)).to(device)
            with torch.no_grad():
                old_log_probs, _ = algorithm.actor.evaluate(
                    flat,
                    mask_tensor,
                    previous_tensor,
                    age_tensor,
                    selected_tensor,
                )
            changed = selected != previous
            target_slots = np.where(selected == no_target, -1, selected).astype(np.int32)
            shaping, shaping_diagnostics = _shaping_reward(
                values,
                selected,
                previous,
                masks,
                active,
                _urgent_attackers(env),
                no_target,
            )
            for key, value in shaping_diagnostics.items():
                counters[key] += value
            counters["no_target"] += int(np.count_nonzero(active & (selected == no_target)))
            counters["active_decisions"] += int(np.count_nonzero(active))
            counters["teacher_decisions"] += int(np.count_nonzero(active & provenance.astype(bool)))
            execution_ages = np.where(changed, 0.0, ages).astype(np.float32)
            option_reward = 0.0
            duration = 0
            final_terminations = {agent: False for agent in agents}
            final_truncations = {agent: False for agent in agents}
            start_observations = flat
            start_targets = selected_tensor
            for low_step in range(int(values["option_interval"])):
                joint_observations = torch.from_numpy(
                    adapter.flatten_agents(observations, agents)
                ).to(device)
                commands, _context = conditioned_actions(
                    low_level,
                    base.actor,
                    adapter,
                    observations,
                    agents,
                    target_slots,
                    count,
                    no_target,
                    device,
                    execution_ages,
                    execution_ages,
                    float(values["target_blend"]),
                )
                if low_level_optimizer is not None:
                    base_actions = base.actor.deterministic(joint_observations)
                    guidance = torch.from_numpy(
                        observed_guidance_actions(
                            env,
                            observations,
                            target_slots,
                        )
                    ).to(device)
                    joint_batch = (
                        joint_observations,
                        start_targets,
                        base_actions,
                        guidance,
                    )
                observations, rewards, final_terminations, final_truncations, _ = env.step(
                    {
                        agent: commands[index].astype(np.float32)
                        for index, agent in enumerate(agents)
                    }
                )
                option_reward += (float(values["gamma"]) ** low_step) * float(
                    next(iter(rewards.values()))
                )
                duration += 1
                if not env.agents:
                    break
            option_reward += shaping
            final_flat = torch.from_numpy(adapter.flatten_agents(observations, agents)).to(device)
            final_previous = torch.from_numpy(selected.astype(np.int64)).to(device)
            final_age = torch.from_numpy(
                np.minimum(
                    1.0,
                    execution_ages + duration / environment.simulation.max_steps,
                ).astype(np.float32)
            ).to(device)
            with torch.no_grad():
                final_value = algorithm.critic(
                    final_flat,
                    final_previous,
                    final_age,
                )
            terminated = float(any(final_terminations.values()))
            truncated = float(any(final_truncations.values()))
            buffer.add(
                start_observations.cpu(),
                mask_tensor.cpu(),
                previous_tensor.cpu(),
                age_tensor.cpu(),
                selected_tensor.cpu(),
                old_log_probs.cpu(),
                values_at_start.cpu(),
                torch.full((count,), option_reward),
                torch.full((count,), terminated),
                torch.full((count,), truncated),
                torch.full((count,), float(duration)),
                torch.from_numpy(active.astype(np.float32)),
                torch.from_numpy(provenance),
                final_value.cpu() if truncated else None,
            )
            previous = selected
            dwell = selected_dwell + duration
            ages = final_age.cpu().numpy()
            if not env.agents:
                metrics = env.get_metrics()
                metrics["episode_seed"] = 900_000 + 10_000 * args.seed + episode_index
                episode_metrics.append(metrics)
                episode_index += 1
                observations, _ = env.reset(seed=900_000 + 10_000 * args.seed + episode_index)
                previous.fill(no_target)
                dwell.fill(0)
                ages.fill(0.0)
        current_flat = torch.from_numpy(adapter.flatten_agents(observations, agents)).to(device)
        with torch.no_grad():
            final_values = algorithm.critic(
                current_flat,
                torch.from_numpy(previous.astype(np.int64)).to(device),
                torch.from_numpy(ages).to(device),
            )
        buffer.finish(
            final_values,
            float(values["gamma"]),
            float(values["gae_lambda"]),
            bool(values["normalize_advantages"]),
        )
        entropy_coefficient = _entropy_coefficient(values, update)
        diagnostics = algorithm.update(
            buffer,
            update,
            entropy_coefficient,
        )
        diagnostics.update(
            {
                "update": float(update),
                "entropy_coefficient": entropy_coefficient,
                "teacher_probability": _teacher_probability(values, update),
                "teacher_provenance_frequency": counters["teacher_decisions"]
                / max(counters["active_decisions"], 1),
                "no_target_frequency": counters["no_target"] / max(counters["active_decisions"], 1),
                "mean_duplicate_assignments": counters["duplicate_assignments"]
                / int(values["rollout_options"]),
                "mean_urgent_unassigned": counters["urgent_unassigned"]
                / int(values["rollout_options"]),
                "invalid_assignments": float(counters["invalid_assignments"]),
                "switch_rate": counters["switches"] / max(counters["active_decisions"], 1),
                "mean_target_entropy_on_collection": float(entropy.mean()),
            }
        )
        if low_level_optimizer is not None and retention is not None and joint_batch is not None:
            joint_observations, joint_targets, base_actions, guidance = joint_batch
            joint_context = build_assignment_context(
                joint_observations,
                joint_targets,
                count,
                no_target,
            )
            valid = joint_context.target_valid
            predicted = low_level(
                joint_observations,
                joint_context,
                base_actions,
            )
            guidance_loss = (
                (predicted[valid] - guidance[valid]).square().mean()
                if torch.any(valid)
                else predicted.sum() * 0.0
            )
            retention_loss = retention.loss(
                low_level,
                joint_observations,
                joint_context,
                base_actions,
            )
            joint_loss = (
                float(values.get("guidance_coefficient", 0.1)) * guidance_loss
                + float(values.get("retention_coefficient", 1.0)) * retention_loss
            )
            low_level_optimizer.zero_grad(set_to_none=True)
            joint_loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(low_level.parameters(), 0.5)
            low_level_optimizer.step()
            diagnostics.update(
                {
                    "low_level_guidance_loss": float(guidance_loss.detach()),
                    "low_level_retention_loss": float(retention_loss.detach()),
                    "low_level_gradient_norm": float(gradient.detach()),
                    "low_level_lr_ratio": args.low_level_lr_ratio,
                }
            )
        history.append(diagnostics)
        print(json.dumps(diagnostics, sort_keys=True))
    env.close()
    run_directory.mkdir(parents=True)
    checkpoint_directory = run_directory / "checkpoints"
    checkpoint_directory.mkdir()
    training_metrics = {
        "updates": history,
        "completed_episodes": episode_metrics,
        "freeze_low_level": args.freeze_low_level,
        "coordination_shaping": bool(values["coordination_shaping"]),
    }
    checkpoint = algorithm.checkpoint(
        low_level_checkpoint=low_level_checkpoint,
        target_initialization=target_initialization,
        training_metrics=training_metrics,
    )
    if not args.freeze_low_level:
        checkpoint["joint_low_level_state_dict"] = low_level.state_dict()
        checkpoint["low_level_lr_ratio"] = args.low_level_lr_ratio
    torch.save(checkpoint, checkpoint_directory / "best_mission.pt")
    (run_directory / "training_metrics.json").write_text(
        json.dumps(training_metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
