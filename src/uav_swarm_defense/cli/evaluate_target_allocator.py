"""Deterministically compare a Stage 4B target allocator with frozen H0."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from uav_swarm_defense.algorithms.hierarchical_target_ppo import (
    HierarchicalTargetPPO,
    TargetPPOConfig,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.hierarchy.assignment_metrics import AssignmentMetrics
from uav_swarm_defense.hierarchy.behavior_cloning import restore_behavior_clone
from uav_swarm_defense.hierarchy.target_actor import TargetOnlyActor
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
    target_curriculum_masks,
)
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import load_seed_file, stage4_partition_role


def _load_allocator(
    kind: str,
    path: str,
    low_level_checkpoint: str | None,
    device: torch.device,
) -> tuple[TargetOnlyActor, str, dict[str, Any]]:
    if kind == "bc":
        actor, bc_payload = restore_behavior_clone(path, device)
        if low_level_checkpoint is None:
            raise ValueError("BC evaluation requires --low-level-checkpoint")
        return actor, low_level_checkpoint, bc_payload
    ppo_payload: dict[str, Any] = torch.load(
        path,
        map_location=device,
        weights_only=False,
    )
    config = TargetPPOConfig(**ppo_payload["config"])
    algorithm = HierarchicalTargetPPO(
        int(ppo_payload["max_defenders"]),
        int(ppo_payload["max_attackers"]),
        config,
        device,
    )
    algorithm.load_checkpoint(ppo_payload, optimizers=False)
    algorithm.actor.eval()
    return (
        algorithm.actor,
        str(ppo_payload["low_level_checkpoint"]),
        ppo_payload,
    )


def _summary(method: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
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


def _write_rows(path: Path, rows: list[dict[str, Any]]) -> None:
    path.mkdir(parents=True)
    with (path / "episode_metrics.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = _summary(path.name, rows)
    (path / "aggregate_metrics.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )


@torch.no_grad()
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allocator-kind", choices=("bc", "ppo"), required=True)
    parser.add_argument("--allocator-checkpoint", required=True)
    parser.add_argument("--low-level-checkpoint")
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--seed-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--option-interval", type=int, default=10)
    parser.add_argument("--minimum-dwell-steps", type=int, default=10)
    parser.add_argument("--target-blend", type=float, default=0.02)
    parser.add_argument("--method-frozen", action="store_true")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    output = Path(args.output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite target evaluation: {output}")
    role = stage4_partition_role(args.seed_file)
    if role in {"sealed_test", "ood_test"} and not args.method_frozen:
        raise ValueError("sealed/OOD evaluation requires an explicitly frozen method")
    device = select_device(args.device)
    actor, low_level_checkpoint, allocator_payload = _load_allocator(
        args.allocator_kind,
        args.allocator_checkpoint,
        args.low_level_checkpoint,
        device,
    )
    environment = load_config(args.env_config)
    low_level, low_payload = restore_target_policy(low_level_checkpoint, device)
    if "joint_low_level_state_dict" in allocator_payload:
        low_level.load_state_dict(allocator_payload["joint_low_level_state_dict"])
    base, _ = restore_algorithm(
        low_payload["base_checkpoint"],
        device,
        environment,
        actor_only=True,
    )
    teacher = ObservableHungarianTeacher(HungarianTeacherConfig())
    seeds = load_seed_file(args.seed_file)
    rows_by_method: dict[str, list[dict[str, Any]]] = {"h0": [], args.allocator_kind: []}
    for method in rows_by_method:
        env = UAVSwarmDefenseParallelEnv(environment)
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        for seed in seeds:
            observations, _ = env.reset(seed=seed)
            count = environment.defenders.max_count
            no_target = environment.attackers.max_count
            targets = np.full(count, no_target, np.int32)
            previous = targets.copy()
            dwell = np.zeros(count, np.int32)
            ages = np.zeros(count, np.float32)
            option_age = args.option_interval
            assignments = AssignmentMetrics()
            decision_count = 0
            active_decisions = 0
            no_target_decisions = 0
            valid_decisions = 0
            teacher_agreements = 0
            entropy_sum = 0.0
            alignment_sum = 0.0
            alignment_count = 0
            while env.agents:
                active = env.active_defender_mask()
                if method == "h0":
                    flat = torch.from_numpy(
                        adapter.flatten_agents(observations, env.possible_agents)
                    ).to(device)
                    commands = base.actor.deterministic(flat).cpu().numpy()
                    commands[~active] = 0.0
                    target_slots = np.full(count, -1, np.int32)
                else:
                    if option_age >= args.option_interval:
                        flat = torch.from_numpy(
                            adapter.flatten_agents(
                                observations,
                                env.possible_agents,
                            )
                        ).to(device)
                        visible = np.stack(
                            [
                                np.asarray(
                                    observations[agent]["attacker_mask"],
                                    bool,
                                )
                                for agent in env.possible_agents
                            ]
                        )
                        masks = target_curriculum_masks(
                            visible,
                            active,
                            allow_no_target_with_visible=True,
                        )
                        lock = (
                            active
                            & (dwell < args.minimum_dwell_steps)
                            & (previous < no_target)
                            & masks[
                                np.arange(count),
                                previous.clip(0, no_target),
                            ]
                        )
                        masks[lock] = False
                        masks[np.flatnonzero(lock), previous[lock]] = True
                        mask_tensor = torch.from_numpy(masks).to(device)
                        previous_tensor = torch.from_numpy(previous.astype(np.int64)).to(device)
                        age_tensor = torch.from_numpy(ages).to(device)
                        selected, _, entropy = actor.act(
                            flat,
                            mask_tensor,
                            previous_tensor,
                            age_tensor,
                            deterministic=True,
                        )
                        proposed = selected.cpu().numpy().astype(np.int32)
                        targets, dwell = enforce_minimum_dwell(
                            proposed,
                            previous,
                            dwell,
                            masks,
                            args.minimum_dwell_steps,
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
                        )
                        teacher_agreements += int(
                            np.count_nonzero(active & (targets == teacher_targets))
                        )
                        active_decisions += int(np.count_nonzero(active))
                        no_target_decisions += int(
                            np.count_nonzero(active & (targets == no_target))
                        )
                        valid_decisions += int(
                            np.count_nonzero(
                                active
                                & masks[
                                    np.arange(count),
                                    targets.clip(0, no_target),
                                ]
                            )
                        )
                        entropy_sum += float(entropy[active].sum().cpu())
                        decision_count += int(np.count_nonzero(active))
                        changed = targets != previous
                        ages = np.where(changed, 0.0, ages)
                        previous = targets.copy()
                        option_age = 0
                    target_slots = np.where(
                        targets == no_target,
                        -1,
                        targets,
                    ).astype(np.int32)
                    commands, context = conditioned_actions(
                        low_level,
                        base.actor,
                        adapter,
                        observations,
                        env.possible_agents,
                        target_slots,
                        count,
                        no_target,
                        device,
                        ages,
                        ages,
                        args.target_blend,
                    )
                    guidance = observed_guidance_actions(
                        env,
                        observations,
                        target_slots,
                    )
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
                        alignment_count += 1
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
                    target_slots,
                    np.where(active, 1, 0).astype(np.int32),
                    active,
                    urgent,
                    environment.simulation.dt,
                )
                option_age += 1
                dwell += 1
                ages = np.minimum(
                    1.0,
                    ages + 1.0 / environment.simulation.max_steps,
                ).astype(np.float32)
            row = env.get_metrics()
            row.update(assignments.to_dict(environment.simulation.dt))
            row.update(
                {
                    "episode_seed": seed,
                    "no_target_frequency": no_target_decisions / max(active_decisions, 1),
                    "valid_target_rate": valid_decisions / max(active_decisions, 1),
                    "teacher_agreement": teacher_agreements / max(active_decisions, 1),
                    "target_entropy": entropy_sum / max(decision_count, 1),
                    "assignment_compliance": alignment_sum / max(alignment_count, 1),
                }
            )
            rows_by_method[method].append(row)
        env.close()
        _write_rows(output / method, rows_by_method[method])
    summaries = [_summary(method, rows) for method, rows in rows_by_method.items()]
    output.mkdir(parents=True, exist_ok=True)
    (output / "comparison_summary.json").write_text(
        json.dumps(summaries, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summaries, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
