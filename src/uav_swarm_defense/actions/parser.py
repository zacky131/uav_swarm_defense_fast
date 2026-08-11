"""Strict action dictionary validation with safe scientific fallbacks."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.state import EpisodeState


@dataclass
class ParsedActions:
    """Validated vectorized commands and per-agent correction flags."""

    motion: NDArray[np.float32]
    deployment: NDArray[np.int32]
    target: NDArray[np.int32]
    role: NDArray[np.int32]
    corrected: NDArray[np.bool_]


def parse_actions(
    actions: dict[str, Any],
    agents: list[str],
    config: EnvironmentConfig,
    state: EpisodeState,
) -> ParsedActions:
    """Validate a complete Parallel API action mapping and correct invalid targets."""
    if set(actions) != set(agents):
        missing, extra = set(agents) - set(actions), set(actions) - set(agents)
        raise ValueError(f"action keys must match agents; missing={missing}, extra={extra}")
    count = len(agents)
    motion = np.zeros((count, 2), np.float32)
    deployment = np.zeros(count, np.int32)
    target = np.full(count, -1, np.int32)
    role = np.full(count, -1, np.int32)
    corrected = np.zeros(count, bool)
    for index, agent in enumerate(agents):
        raw = actions[agent]
        if config.action.profile == "motion":
            command = np.asarray(raw, dtype=np.float32)
        else:
            required = {"motion", "deployment", "target"}
            if config.action.profile == "hierarchical":
                required.add("role")
            if not isinstance(raw, dict) or not required <= raw.keys():
                raise ValueError(f"{agent}: hybrid action must contain motion, deployment, target")
            command = np.asarray(raw["motion"], dtype=np.float32)
            deployment[index] = int(raw["deployment"])
            target[index] = int(raw["target"])
            if config.action.profile == "hierarchical":
                role[index] = int(raw["role"])
                if role[index] not in (0, 1, 2, 3):
                    raise ValueError(f"{agent}: role is out of bounds")
            if deployment[index] not in (0, 1, 2):
                raise ValueError(f"{agent}: deployment is out of bounds")
        if command.shape != (2,) or not np.isfinite(command).all():
            raise ValueError(f"{agent}: motion must be finite with shape (2,)")
        if np.any(np.abs(command) > 1.0):
            raise ValueError(f"{agent}: normalized motion is outside [-1, 1]")
        motion[index] = command
        if config.action.profile in {"hybrid", "hierarchical"}:
            selected = target[index]
            no_target = config.attackers.max_count
            if selected == no_target:
                target[index] = -1
            elif (
                selected < 0
                or selected >= config.attackers.max_count
                or not state.attackers.active_mask[selected]
            ):
                target[index] = -1
                corrected[index] = True
    return ParsedActions(motion, deployment, target, role, corrected)
