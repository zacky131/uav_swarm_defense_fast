"""Spawn schedule reproducibility and bounds."""

import numpy as np

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.spawning import build_spawn_schedule


def poisson_config() -> EnvironmentConfig:
    data = EnvironmentConfig().model_dump()
    data["spawn"]["mode"] = "poisson"
    return EnvironmentConfig.model_validate(data)


def test_schedule_same_seed_is_equal(easy_config: EnvironmentConfig) -> None:
    first = build_spawn_schedule(easy_config, np.random.default_rng(4))
    second = build_spawn_schedule(easy_config, np.random.default_rng(4))
    assert first == second


def test_poisson_same_seed_is_equal() -> None:
    config = poisson_config()
    assert build_spawn_schedule(config, np.random.default_rng(9)) == build_spawn_schedule(
        config, np.random.default_rng(9)
    )


def test_poisson_different_seed_differs() -> None:
    config = poisson_config()
    assert build_spawn_schedule(config, np.random.default_rng(9)) != build_spawn_schedule(
        config, np.random.default_rng(10)
    )


def test_schedule_never_exceeds_slots(easy_config: EnvironmentConfig) -> None:
    schedule = build_spawn_schedule(easy_config, np.random.default_rng(1))
    assert len(schedule) == easy_config.attackers.episode_total
    assert max(event.slot for event in schedule) < easy_config.attackers.max_count
