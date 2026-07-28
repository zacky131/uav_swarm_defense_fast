"""Structural checkpoint/environment compatibility validation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from gymnasium import spaces

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.version import __version__


def _canonical(value: Any) -> Any:
    """Normalize tuples and mapping order through a JSON representation."""
    return json.loads(json.dumps(value, sort_keys=True))


def observation_layout_hash(layout: dict[str, Any]) -> str:
    """Return a stable SHA-256 identity for an observation layout."""
    payload = json.dumps(_canonical(layout), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _minor_version(version: str) -> tuple[int, int]:
    try:
        major, minor, _patch = version.split(".", maxsplit=2)
        return int(major), int(minor)
    except (ValueError, TypeError) as error:
        raise ValueError(f"invalid package version in checkpoint: {version!r}") from error


def validate_checkpoint_environment(
    checkpoint: dict[str, Any],
    environment_config: EnvironmentConfig,
    adapter: ObservationAdapter,
    action_space: spaces.Space[Any],
) -> None:
    """Require full structural compatibility while allowing scenario changes."""
    if environment_config.action.profile != "motion":
        raise ValueError("checkpoint evaluation requires motion-only actions")
    if (
        environment_config.action.allow_activation
        or environment_config.action.allow_return_to_reserve
    ):
        raise ValueError("checkpoint evaluation requires deployment actions disabled")
    expected_layout = _canonical(checkpoint["observation_layout"])
    actual_layout = _canonical(adapter.layout.to_dict())
    if actual_layout != expected_layout:
        raise ValueError(
            "evaluation observation layout is checkpoint-incompatible: "
            f"expected {expected_layout}, received {actual_layout}"
        )
    description = checkpoint.get("action_space_description")
    if (
        not isinstance(action_space, spaces.Box)
        or action_space.shape != (2,)
        or description != {"type": "Box", "shape": [2], "low": -1, "high": 1}
    ):
        raise ValueError("evaluation action space is checkpoint-incompatible")
    checkpoint_version = checkpoint.get("package_version")
    if not isinstance(checkpoint_version, str) or _minor_version(
        checkpoint_version
    ) != _minor_version(__version__):
        raise ValueError(
            f"checkpoint package {checkpoint_version!r} is incompatible with {__version__}"
        )
