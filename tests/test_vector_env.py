"""Synchronous vector environment determinism and auto-reset tests."""

from pathlib import Path

import numpy as np

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.vector_env.synchronous import SynchronousVectorEnv


def test_vector_env_independent_seeds_and_shapes() -> None:
    vector = SynchronousVectorEnv("configs/stage2/easy_motion.yaml", 2)
    result = vector.reset([5, 6])
    assert result.observations.shape == (2, 2, 106)
    assert result.states.shape == (2, 68)
    assert not np.array_equal(result.observations[0], result.observations[1])
    vector.close()


def test_auto_reset_preserves_final_observation() -> None:
    config = load_config(Path("configs/stage2/easy_motion.yaml"))
    config.simulation.max_steps = 1
    vector = SynchronousVectorEnv(config, 1, auto_reset=True)
    vector.reset([2])
    result = vector.step(np.zeros((1, 2, 2), np.float32))
    assert result.truncated.all()
    assert not np.array_equal(result.final_states, result.states)
    vector.close()
