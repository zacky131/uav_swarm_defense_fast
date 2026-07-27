"""Shared small deterministic test fixtures."""

from __future__ import annotations

from pathlib import Path

import pytest

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.config.models import EnvironmentConfig


@pytest.fixture
def easy_config() -> EnvironmentConfig:
    """Return the repository's deterministic two-defender configuration."""
    return load_config(Path(__file__).parents[1] / "configs/easy_debug.yaml")
