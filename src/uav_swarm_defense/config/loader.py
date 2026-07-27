"""YAML loading with deterministic recursive default merging."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml

from uav_swarm_defense.config.models import EnvironmentConfig


def recursive_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Return a recursively merged copy without modifying either input."""
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = recursive_merge(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def _read_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"configuration root must be a mapping: {path}")
    return data


def load_config(path: str | Path) -> EnvironmentConfig:
    """Load a YAML file, merging scenarios over adjacent ``default.yaml``."""
    config_path = Path(path).expanduser().resolve()
    data = _read_yaml(config_path)
    default_path = config_path.parent / "default.yaml"
    if config_path.name != "default.yaml" and default_path.exists():
        data = recursive_merge(_read_yaml(default_path), data)
    return EnvironmentConfig.model_validate(data)
