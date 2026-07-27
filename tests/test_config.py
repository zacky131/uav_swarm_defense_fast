"""Configuration loading and physical validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from uav_swarm_defense.config.loader import load_config, recursive_merge
from uav_swarm_defense.config.models import EnvironmentConfig


def test_yaml_loading_is_deterministic(easy_config: EnvironmentConfig) -> None:
    assert easy_config == load_config("configs/easy_debug.yaml")
    assert easy_config.schema_version == "1.0"


def test_recursive_merge_preserves_nested_defaults() -> None:
    assert recursive_merge({"a": {"b": 1, "c": 2}}, {"a": {"c": 3}}) == {"a": {"b": 1, "c": 3}}


@pytest.mark.parametrize(
    ("section", "field", "value"),
    [
        ("simulation", "dt", 0),
        ("simulation", "max_steps", 0),
        ("defenders", "capture_radius", 0),
        ("attackers", "max_count", 0),
    ],
)
def test_invalid_positive_values_rejected(section: str, field: str, value: float) -> None:
    data = EnvironmentConfig().model_dump()
    data[section][field] = value
    with pytest.raises(ValidationError):
        EnvironmentConfig.model_validate(data)


def test_unknown_fields_rejected() -> None:
    with pytest.raises(ValidationError):
        EnvironmentConfig.model_validate({"unknown": 1})


def test_cross_field_constraints() -> None:
    data = EnvironmentConfig().model_dump()
    data["defenders"]["initial_active_count"] = 9
    with pytest.raises(ValidationError, match="initial active"):
        EnvironmentConfig.model_validate(data)
