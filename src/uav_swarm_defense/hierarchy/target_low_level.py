"""Training, checkpointing, and execution helpers for target-conditioned motion."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import torch
from numpy.typing import NDArray

from uav_swarm_defense.controllers.guidance import KinematicGuidanceController
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.hierarchy.assignment_context import (
    AssignmentContext,
    build_assignment_context,
)
from uav_swarm_defense.hierarchy.target_conditioning import (
    TargetConditionedMotionPolicy,
    TargetRelationMotionPolicy,
)
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def observed_guidance_actions(
    env: UAVSwarmDefenseParallelEnv,
    observations: dict[str, dict[str, Any]],
    targets: NDArray[np.int32],
) -> NDArray[np.float32]:
    """Build teacher actions from ego state and noisy local target tracks only."""
    guidance = KinematicGuidanceController(env.config.defenders)
    result = np.zeros((env.config.defenders.max_count, 2), np.float32)
    defenders = env._state.defenders
    x_span = env.config.arena.x_max - env.config.arena.x_min
    y_span = env.config.arena.y_max - env.config.arena.y_min
    for index, agent in enumerate(env.possible_agents):
        target = int(targets[index])
        if (
            not defenders.active_mask[index]
            or target < 0
            or target >= env.config.attackers.max_count
            or not observations[agent]["attacker_mask"][target]
        ):
            continue
        feature = observations[agent]["attackers"][target]
        relative = np.asarray(
            [feature[0] * x_span, feature[1] * y_span],
            np.float32,
        )
        relative_velocity = np.asarray(
            [
                feature[2] * env.config.attackers.max_speed,
                feature[3] * env.config.attackers.max_speed,
            ],
            np.float32,
        )
        result[index] = guidance.command(
            defenders.positions[index],
            float(defenders.headings[index]),
            float(defenders.speeds[index]),
            defenders.positions[index] + relative,
            defenders.velocities[index] + relative_velocity,
        )
    return result


class TargetMotionPolicy(Protocol):
    """Execution interface shared by Stage 4B and Stage 4C conditioners."""

    def __call__(
        self,
        observations: torch.Tensor,
        context: AssignmentContext,
        base_actions: torch.Tensor,
    ) -> torch.Tensor: ...


@torch.no_grad()
def conditioned_actions(
    policy: TargetMotionPolicy,
    base_actor: Any,
    adapter: ObservationAdapter,
    observations: dict[str, dict[str, Any]],
    agents: list[str],
    targets: NDArray[np.int32],
    max_defenders: int,
    max_attackers: int,
    device: torch.device,
    assignment_age: NDArray[np.float32] | None = None,
    time_since_change: NDArray[np.float32] | None = None,
    target_blend: float = 1.0,
) -> tuple[NDArray[np.float32], AssignmentContext]:
    """Execute the learned conditioner with local observations only."""
    flat = torch.from_numpy(adapter.flatten_agents(observations, agents)).to(device)
    slots = torch.from_numpy(np.where(targets >= 0, targets, max_attackers).astype(np.int64)).to(
        device
    )
    ages = (
        None
        if assignment_age is None
        else torch.from_numpy(assignment_age.astype(np.float32)).to(device)
    )
    changes = (
        None
        if time_since_change is None
        else torch.from_numpy(time_since_change.astype(np.float32)).to(device)
    )
    context = build_assignment_context(
        flat,
        slots,
        max_defenders,
        max_attackers,
        ages,
        changes,
    )
    base = base_actor.deterministic(flat)
    conditioned = policy(flat, context, base)
    blended = torch.where(
        context.target_valid.unsqueeze(-1),
        (1.0 - target_blend) * base + target_blend * conditioned,
        base,
    ).clamp(-1.0, 1.0)
    return blended.cpu().numpy().astype(np.float32), context


def target_policy_checkpoint(
    policy: TargetConditionedMotionPolicy | TargetRelationMotionPolicy,
    base_checkpoint: str | Path,
    environment: dict[str, Any],
    seed: int,
    training_metrics: dict[str, float],
) -> dict[str, Any]:
    """Return a self-describing target-conditioned motion checkpoint."""
    base_path = Path(base_checkpoint)
    policy_type = "relation" if isinstance(policy, TargetRelationMotionPolicy) else "output_blend"
    return {
        "stage4b_schema_version": "1.0",
        "stage4c_policy_type": policy_type,
        "policy_configuration": {
            "max_defenders": getattr(policy, "max_defenders", None),
            "max_attackers": getattr(policy, "max_attackers", None),
            "hidden_size": getattr(policy, "hidden_size", None),
            "use_target_latent": getattr(policy, "use_target_latent", None),
        },
        "component": "target_conditioned_low_level",
        "seed": seed,
        "base_checkpoint": base_path.as_posix(),
        "base_checkpoint_sha256": hashlib.sha256(base_path.read_bytes()).hexdigest(),
        "environment_config": environment,
        "policy_state_dict": policy.state_dict(),
        "training_metrics": training_metrics,
        "information_boundary": "local structured observations and explicit target slot only",
    }


def restore_target_policy(
    path: str | Path,
    device: torch.device,
) -> tuple[TargetConditionedMotionPolicy | TargetRelationMotionPolicy, dict[str, Any]]:
    """Restore a backward-compatible Stage 4B or Stage 4C motion policy."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if payload.get("stage4b_schema_version") != "1.0":
        raise ValueError("unsupported target-conditioned checkpoint schema")
    policy: TargetConditionedMotionPolicy | TargetRelationMotionPolicy
    if payload.get("stage4c_policy_type", "output_blend") == "relation":
        configuration = payload["policy_configuration"]
        policy = TargetRelationMotionPolicy(
            int(configuration["max_defenders"]),
            int(configuration["max_attackers"]),
            int(configuration["hidden_size"]),
            use_target_latent=bool(configuration["use_target_latent"]),
        ).to(device)
    else:
        policy = TargetConditionedMotionPolicy().to(device)
    policy.load_state_dict(payload["policy_state_dict"])
    policy.eval()
    return policy, payload
