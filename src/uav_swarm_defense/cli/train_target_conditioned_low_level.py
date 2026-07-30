"""Train the Stage 4B low-level target conditioner from observed-track guidance."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import yaml

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.assignment_context import build_assignment_context
from uav_swarm_defense.hierarchy.target_conditioning import (
    TargetConditionedMotionPolicy,
)
from uav_swarm_defense.hierarchy.target_low_level import (
    observed_guidance_actions,
    target_policy_checkpoint,
)
from uav_swarm_defense.hierarchy.teacher_assignment import (
    HungarianTeacherConfig,
    ObservableHungarianTeacher,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeding import seed_everything
from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    reject_stage4_test_partition,
)


def _select_targets(
    env: UAVSwarmDefenseParallelEnv,
    episode_index: int,
) -> np.ndarray:
    targets = np.full(env.config.defenders.max_count, -1, np.int32)
    active_attackers = np.flatnonzero(env._state.attackers.active_mask)
    for defender in np.flatnonzero(env.active_defender_mask()):
        visible = active_attackers[env._last_sensing.visibility[defender, active_attackers]]
        if visible.size:
            targets[defender] = int(visible[(episode_index + defender) % visible.size])
    return targets


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--learning-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--teacher-config")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    reject_stage4_test_partition(args.seed_file, "target-conditioned trainer")
    run = Path("runs") / args.run_name
    if run.exists():
        raise FileExistsError(f"refusing to overwrite target-conditioned run: {run}")
    settings = yaml.safe_load(Path(args.learning_config).read_text(encoding="utf-8"))
    teacher_controller = None
    if args.teacher_config:
        teacher_values = yaml.safe_load(Path(args.teacher_config).read_text(encoding="utf-8"))
        teacher_controller = ObservableHungarianTeacher(HungarianTeacherConfig(**teacher_values))
    environment = load_config(args.env_config)
    seeds = load_seed_file(args.seed_file)
    device = select_device(args.device)
    seed_everything(args.seed, False)
    base, _ = restore_algorithm(
        args.base_checkpoint,
        device,
        environment,
        actor_only=True,
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    observations_store: list[torch.Tensor] = []
    targets_store: list[torch.Tensor] = []
    base_store: list[torch.Tensor] = []
    teacher_store: list[torch.Tensor] = []
    maximum_samples = int(settings["maximum_samples"])
    for episode_index, episode_seed in enumerate(seeds):
        observations, _ = env.reset(seed=episode_seed)
        previous = np.full(environment.defenders.max_count, -1, np.int32)
        dwell = np.zeros(environment.defenders.max_count, np.int32)
        while env.agents and sum(value.shape[0] for value in observations_store) < maximum_samples:
            target_array = (
                _select_targets(env, episode_index)
                if teacher_controller is None
                else teacher_controller.select_targets(env, previous, dwell)
            )
            changed = target_array != previous
            dwell = np.where(changed, 0, dwell + 1).astype(np.int32)
            previous = target_array.copy()
            flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
            with torch.no_grad():
                base_actions = base.actor.deterministic(flat.to(device)).cpu()
            teacher_actions = torch.from_numpy(
                observed_guidance_actions(env, observations, target_array)
            )
            slots = torch.from_numpy(
                np.where(
                    target_array >= 0,
                    target_array,
                    environment.attackers.max_count,
                ).astype(np.int64)
            )
            context = build_assignment_context(
                flat,
                slots,
                environment.defenders.max_count,
                environment.attackers.max_count,
            )
            valid = context.target_valid
            if torch.any(valid):
                observations_store.append(flat[valid])
                targets_store.append(slots[valid])
                base_store.append(base_actions[valid])
                teacher_store.append(teacher_actions[valid])
            actions = {
                agent: teacher_actions[index].numpy().astype(np.float32)
                for index, agent in enumerate(env.possible_agents)
            }
            observations, _, _, _, _ = env.step(actions)
        if sum(value.shape[0] for value in observations_store) >= maximum_samples:
            break
    env.close()
    if not observations_store:
        raise RuntimeError("no visible assigned-target training samples were collected")
    flat_samples = torch.cat(observations_store)[:maximum_samples].to(device)
    slot_samples = torch.cat(targets_store)[:maximum_samples].to(device)
    base_samples = torch.cat(base_store)[:maximum_samples].to(device)
    teacher_samples = torch.cat(teacher_store)[:maximum_samples].to(device)
    policy = TargetConditionedMotionPolicy().to(device)
    optimizer = torch.optim.Adam(policy.parameters(), lr=float(settings["learning_rate"]))
    generator = torch.Generator().manual_seed(args.seed)
    final_loss = 0.0
    maximum_gradient_norm = 0.0
    for _epoch in range(int(settings["epochs"])):
        permutation = torch.randperm(flat_samples.shape[0], generator=generator)
        for indexes in permutation.split(int(settings["batch_size"])):
            batch_observations = flat_samples[indexes]
            context = build_assignment_context(
                batch_observations,
                slot_samples[indexes],
                environment.defenders.max_count,
                environment.attackers.max_count,
            )
            predicted = policy(
                batch_observations,
                context,
                base_samples[indexes],
            )
            loss = (predicted - teacher_samples[indexes]).square().mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
            optimizer.step()
            final_loss = float(loss.detach())
            maximum_gradient_norm = max(maximum_gradient_norm, float(gradient))
    with torch.no_grad():
        full_context = build_assignment_context(
            flat_samples,
            slot_samples,
            environment.defenders.max_count,
            environment.attackers.max_count,
        )
        fitted = policy(flat_samples, full_context, base_samples)
        mse = float((fitted - teacher_samples).square().mean())
        agreement = float(
            torch.mean((torch.sign(fitted[:, 1]) == torch.sign(teacher_samples[:, 1])).float())
        )
    metrics = {
        "samples": float(flat_samples.shape[0]),
        "final_minibatch_loss": final_loss,
        "full_dataset_mse": mse,
        "turn_direction_agreement": agreement,
        "maximum_gradient_norm": maximum_gradient_norm,
        "all_diagnostics_finite": float(
            np.isfinite([final_loss, mse, agreement, maximum_gradient_norm]).all()
        ),
    }
    run.mkdir(parents=True)
    checkpoint_dir = run / "checkpoints"
    checkpoint_dir.mkdir()
    torch.save(
        target_policy_checkpoint(
            policy,
            args.base_checkpoint,
            environment.model_dump(mode="json"),
            args.seed,
            metrics,
        ),
        checkpoint_dir / "best_mission.pt",
    )
    (run / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
