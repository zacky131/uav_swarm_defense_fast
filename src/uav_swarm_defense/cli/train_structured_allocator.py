"""Mission fine-tune a structured allocator with frozen low-level control."""

from __future__ import annotations

import argparse
import json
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
from uav_swarm_defense.allocation.sinkhorn import (
    masked_sinkhorn,
    temperature_at_step,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.target_low_level import (
    conditioned_actions,
    restore_target_policy,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeding import seed_everything
from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    reject_stage4_test_partition,
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-config", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--allocation-config", required=True)
    parser.add_argument("--allocator-checkpoint", required=True)
    parser.add_argument("--low-level-checkpoint", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    reject_stage4_test_partition(args.seed_file, "structured allocator trainer")
    run = Path("runs") / args.run_name
    if run.exists():
        raise FileExistsError(f"refusing to overwrite structured allocator run: {run}")
    settings: dict[str, Any] = yaml.safe_load(
        Path(args.learning_config).read_text(encoding="utf-8")
    )
    allocation_values = yaml.safe_load(Path(args.allocation_config).read_text(encoding="utf-8"))
    allocation_config = ObservableHungarianConfig(**allocation_values)
    environment = load_config(args.env_config)
    seeds = load_seed_file(args.seed_file)
    device = select_device(args.device)
    seed_everything(args.seed, False)
    payload = torch.load(
        args.allocator_checkpoint,
        map_location="cpu",
        weights_only=False,
    )
    schema = payload["model_schema"]
    model = PairwiseScoreNetwork(
        int(schema["defender_dim"]),
        int(schema["threat_dim"]),
        int(schema["hidden_size"]),
    )
    model.load_state_dict(payload["model_state_dict"])
    optimizer = torch.optim.Adam(model.parameters(), lr=float(settings["learning_rate"]))
    target_policy, target_payload = restore_target_policy(
        args.low_level_checkpoint,
        device,
    )
    base, _ = restore_algorithm(
        target_payload["base_checkpoint"],
        device,
        environment,
        actor_only=True,
    )
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    episodes = int(settings["episodes"])
    baseline = 0.0
    returns = []
    losses = []
    soft_selection_probabilities = []
    for episode in range(episodes):
        scenario_seed = seeds[episode % len(seeds)] + 200_000 * (episode // len(seeds))
        observations, _ = env.reset(seed=scenario_seed)
        teacher = ObservableHungarianAllocator(allocation_config)
        targets = np.full(environment.defenders.max_count, -1, np.int32)
        ages = np.zeros(environment.defenders.max_count, np.float32)
        changes = np.zeros(environment.defenders.max_count, np.float32)
        log_terms = []
        retention_terms = []
        entropy_terms = []
        episode_return = 0.0
        step = 0
        while env.agents:
            if step % int(settings["option_interval"]) == 0:
                state = fuse_observable_tracks(
                    observations,
                    env.possible_agents,
                    environment,
                    previous_assignment=targets,
                    assignment_age=ages,
                )
                scores = model(state)
                mask = allocation_mask(state)
                temperature = temperature_at_step(
                    episode,
                    float(settings["temperature_start"]),
                    float(settings["temperature_end"]),
                    episodes,
                )
                soft = masked_sinkhorn(
                    scores.detach(),
                    mask,
                    environment.attackers.max_count,
                    temperature=temperature,
                    iterations=int(settings["sinkhorn_iterations"]),
                )
                noise = -torch.log(-torch.log(torch.rand_like(scores).clamp(1e-6, 1.0 - 1e-6)))
                sampled = hard_project(
                    scores + temperature * noise,
                    mask,
                    environment.attackers.max_count,
                )
                soft_selection_probabilities.append(float(soft[sampled.matrix].mean()))
                teacher_assignment = teacher.select(state, step)
                log_rows = torch.log_softmax(
                    scores.masked_fill(~mask, -1e9) / temperature,
                    dim=-1,
                )
                log_terms.append(log_rows[sampled.matrix].mean())
                retention_terms.append(-log_rows[teacher_assignment.matrix].mean())
                row_probabilities = torch.exp(log_rows).masked_fill(~mask, 0.0)
                entropy_terms.append(-(row_probabilities * log_rows).sum(dim=-1).mean())
                new_targets = sampled.targets.numpy().astype(np.int32)
                changed = new_targets != targets
                ages = np.where(changed, 0.0, ages + 1.0).astype(np.float32)
                changes = np.where(changed, 0.0, changes + 1.0).astype(np.float32)
                targets = new_targets
            commands, _ = conditioned_actions(
                target_policy,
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
                float(settings["target_blend"]),
            )
            observations, rewards, _, _, _ = env.step(
                {agent: commands[index] for index, agent in enumerate(env.possible_agents)}
            )
            episode_return += float(np.mean(list(rewards.values()))) if rewards else 0.0
            step += 1
        advantage = float(np.clip(episode_return - baseline, -5.0, 5.0))
        baseline = (
            float(settings["baseline_decay"]) * baseline
            + (1.0 - float(settings["baseline_decay"])) * episode_return
        )
        policy_loss = -advantage * torch.stack(log_terms).mean()
        retention_loss = torch.stack(retention_terms).mean()
        entropy = torch.stack(entropy_terms).mean()
        loss = (
            policy_loss
            + float(settings["teacher_retention_coefficient"]) * retention_loss
            - float(settings["entropy_coefficient"]) * entropy
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        returns.append(episode_return)
        losses.append(float(loss.detach()))
    env.close()
    metrics = {
        "seed": args.seed,
        "episodes": episodes,
        "mean_training_return": float(np.mean(returns)),
        "final_10_episode_return": float(np.mean(returns[-10:])),
        "final_loss": losses[-1],
        "all_diagnostics_finite": bool(np.isfinite(returns + losses).all()),
        "low_level_frozen": True,
        "hard_projection_training": "sampled score-function estimator",
        "teacher_retention": float(settings["teacher_retention_coefficient"]),
        "mean_selected_sinkhorn_probability": float(np.mean(soft_selection_probabilities)),
    }
    run.mkdir(parents=True)
    checkpoint_dir = run / "checkpoints"
    checkpoint_dir.mkdir()
    retained = {
        **payload,
        "component": "mission_finetuned_pairwise_sinkhorn_allocator",
        "mission_finetuning": metrics,
        "model_state_dict": model.state_dict(),
    }
    torch.save(retained, checkpoint_dir / "best.pt")
    torch.save(retained, checkpoint_dir / "latest.pt")
    (run / "training_metrics.json").write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    (run / "resolved_learning_config.yaml").write_text(
        yaml.safe_dump(settings, sort_keys=True),
        encoding="utf-8",
    )
    print(json.dumps(metrics, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
