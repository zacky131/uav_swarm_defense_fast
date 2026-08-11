"""Assignment-conditioned execution around a frozen graph motion controller."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from uav_swarm_defense.controllers.guidance import KinematicGuidanceController
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.policies.base import pack_action

ROLE_GUIDANCE_BLEND = {
    0: 0.0,
    1: 0.65,
    2: 0.35,
    3: 0.50,
}


class AssignmentConditionedController:
    """Blend learned local motion with target-specific observed-track guidance."""

    def __init__(self, algorithm: Any, device: torch.device) -> None:
        self.algorithm = algorithm
        self.device = device

    @torch.no_grad()
    def actions(
        self,
        env: UAVSwarmDefenseParallelEnv,
        observations: dict[str, dict[str, Any]],
        targets: NDArray[np.integer],
        roles: NDArray[np.integer],
    ) -> dict[str, Any]:
        """Execute using only local observations and each defender's self state."""
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        flat = adapter.flatten_agents(observations, env.possible_agents)
        learned = (
            self.algorithm.actor.deterministic(torch.from_numpy(flat).to(self.device)).cpu().numpy()
        )
        guidance = KinematicGuidanceController(env.config.defenders)
        actions: dict[str, Any] = {}
        defenders = env._state.defenders
        x_span = env.config.arena.x_max - env.config.arena.x_min
        y_span = env.config.arena.y_max - env.config.arena.y_min
        for index, agent in enumerate(env.possible_agents):
            target = int(targets[index])
            role = int(roles[index])
            command = learned[index]
            visible = 0 <= target < env.config.attackers.max_count and bool(
                observations[agent]["attacker_mask"][target]
            )
            if visible and defenders.active_mask[index]:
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
                observed_position = defenders.positions[index] + relative
                observed_velocity = defenders.velocities[index] + relative_velocity
                guided = guidance.command(
                    defenders.positions[index],
                    float(defenders.headings[index]),
                    float(defenders.speeds[index]),
                    observed_position,
                    observed_velocity,
                )
                blend = ROLE_GUIDANCE_BLEND[role]
                command = (1.0 - blend) * command + blend * guided
            command = np.clip(command, -1.0, 1.0).astype(np.float32)
            if not defenders.active_mask[index]:
                command.fill(0.0)
            actions[agent] = pack_action(env, command, target, role=role)
        return actions


def local_target_masks(
    observations: dict[str, dict[str, Any]],
    agents: list[str],
) -> NDArray[np.bool_]:
    """Build actor-safe target masks with a no-target final column."""
    visible = np.stack([np.asarray(observations[agent]["attacker_mask"], bool) for agent in agents])
    return np.concatenate(
        (visible, np.ones((len(agents), 1), dtype=bool)),
        axis=-1,
    )


def role_masks(active: NDArray[np.bool_]) -> NDArray[np.bool_]:
    """Allow reserve for inactive defenders and tactical roles for active ones."""
    result = np.zeros((active.size, 4), dtype=bool)
    result[~active, 0] = True
    result[active, 1:] = True
    return result
