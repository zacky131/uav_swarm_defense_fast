"""Configuration validation helpers."""

from uav_swarm_defense.config.models import EnvironmentConfig


def validate_config(config: EnvironmentConfig) -> EnvironmentConfig:
    """Revalidate and return a configuration, useful at API boundaries."""
    return EnvironmentConfig.model_validate(config.model_dump())
