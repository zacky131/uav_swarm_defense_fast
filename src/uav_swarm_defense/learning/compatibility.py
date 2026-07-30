"""Structural checkpoint/environment compatibility validation."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from gymnasium import spaces

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.graph_learning.checkpoint_schema import (
    graph_checkpoint_schema,
    validate_graph_feature_schema,
)
from uav_swarm_defense.learning.config import TrainingConfig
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
    graph_schema = checkpoint.get("graph_schema")
    if graph_schema is not None:
        learning = TrainingConfig.model_validate(checkpoint["learning_config"])
        actual_graph_schema = graph_checkpoint_schema(learning, environment_config)
        validate_graph_feature_schema(graph_schema, actual_graph_schema)
        if graph_schema.get("actor_model_type") == "flat":
            expected_layout = _canonical(checkpoint["observation_layout"])
            actual_layout = _canonical(adapter.layout.to_dict())
            if actual_layout != expected_layout:
                raise ValueError(
                    "flat actor in graph-critic checkpoint requires exact observation layout"
                )
    else:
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
    checkpoint_minor = (
        _minor_version(checkpoint_version) if isinstance(checkpoint_version, str) else None
    )
    current_minor = _minor_version(__version__)
    compatible_version = isinstance(checkpoint_version, str) and (
        checkpoint_minor == current_minor
        or (
            checkpoint.get("schema_version") in {"2.0", "2.1", "2.2"} and checkpoint_minor == (0, 2)
        )
        or (
            checkpoint.get("schema_version") == "3.0"
            and checkpoint_minor == (0, 2)
            and current_minor == (0, 3)
        )
        or (
            checkpoint.get("schema_version") == "3.0"
            and checkpoint_minor in {(0, 2), (0, 3)}
            and current_minor == (0, 4)
        )
    )
    if not compatible_version:
        raise ValueError(
            f"checkpoint package {checkpoint_version!r} is incompatible with {__version__}"
        )
