"""Common policy interface and registry."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

if TYPE_CHECKING:
    from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv


class Policy(Protocol):
    """Policy used by evaluation rollouts."""

    def act(
        self,
        env: UAVSwarmDefenseParallelEnv,
        observations: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Return one valid action for each active PettingZoo agent."""
        ...


def create_policy(name: str) -> Policy:
    """Create a built-in heuristic by its CLI name."""
    from uav_swarm_defense.policies.assignment_policy import AssignmentPolicy
    from uav_swarm_defense.policies.earliest_penetration import EarliestPenetrationPolicy
    from uav_swarm_defense.policies.extension_heuristics import (
        ExtensionHeuristicPolicy,
        LocalObservationLeadPolicy,
    )
    from uav_swarm_defense.policies.nearest_attacker import NearestAttackerPolicy
    from uav_swarm_defense.policies.random_policy import RandomPolicy
    from uav_swarm_defense.policies.reachability_greedy import ReachabilityGreedyPolicy

    policies: dict[str, Policy] = {
        "random": RandomPolicy(),
        "nearest_attacker": NearestAttackerPolicy(),
        "earliest_penetration": EarliestPenetrationPolicy(),
        "reachability_greedy": ReachabilityGreedyPolicy(),
        "assignment": AssignmentPolicy(),
        "nearest_pursuit": ExtensionHeuristicPolicy("nearest_pursuit"),
        "hungarian_pursuit": ExtensionHeuristicPolicy("hungarian_pursuit"),
        "hungarian_lead": ExtensionHeuristicPolicy("hungarian_lead"),
        "local_nearest_lead": LocalObservationLeadPolicy("nearest"),
        "local_doctrine_lead": LocalObservationLeadPolicy("doctrine"),
        # avoidance parameters tuned on validation seeds (scripts/extension_review/tune_local_scripted.py)
        "local_nearest_lead_tuned": LocalObservationLeadPolicy("nearest", avoid_factor=8.0, avoid_gain=1.5),
        "local_doctrine_lead_tuned": LocalObservationLeadPolicy("doctrine", avoid_factor=12.0, avoid_gain=3.0),
    }
    try:
        return policies[name]
    except KeyError as error:
        raise ValueError(f"unknown policy {name!r}; choose one of {sorted(policies)}") from error


def pack_action(
    env: UAVSwarmDefenseParallelEnv,
    motion: np.ndarray,
    target: int = -1,
    deployment: int = 0,
    role: int = 1,
) -> Any:
    """Pack controller output into the configured action profile."""
    if env.config.action.profile == "motion":
        return np.asarray(motion, np.float32)
    target_action = env.config.attackers.max_count if target < 0 else int(target)
    result = {
        "motion": np.asarray(motion, np.float32),
        "deployment": int(deployment),
        "target": target_action,
    }
    if env.config.action.profile == "hierarchical":
        result["role"] = int(role)
    return result


class TargetPolicy:
    """Base for deterministic target selectors backed by kinematic guidance."""

    def select_targets(self, env: UAVSwarmDefenseParallelEnv) -> np.ndarray:
        """Return stable attacker slots or ``-1`` for each defender."""
        raise RuntimeError("TargetPolicy requires a concrete target-selection implementation")

    def act(
        self,
        env: UAVSwarmDefenseParallelEnv,
        observations: dict[str, Any],
        rng: np.random.Generator,
    ) -> dict[str, Any]:
        """Guide every active defender to its selected stable attacker slot."""
        del observations, rng
        from uav_swarm_defense.controllers.guidance import KinematicGuidanceController

        targets = self.select_targets(env)
        controller = KinematicGuidanceController(env.config.defenders)
        result: dict[str, Any] = {}
        defenders, attackers = env._state.defenders, env._state.attackers
        for index, agent in enumerate(env.agents):
            target = int(targets[index])
            if target >= 0 and attackers.active_mask[target] and defenders.active_mask[index]:
                motion = controller.command(
                    defenders.positions[index],
                    float(defenders.headings[index]),
                    float(defenders.speeds[index]),
                    attackers.positions[target],
                    attackers.velocities[target],
                )
            else:
                motion = np.zeros(2, np.float32)
            result[agent] = pack_action(env, motion, target)
        return result
