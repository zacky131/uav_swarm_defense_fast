"""Short no-training smoke test for mixed populations and observation delay."""

from __future__ import annotations

import argparse
import json

import numpy as np

from scripts.journal_extension.common import (
    JOURNAL_PROTOCOL_VERSION,
    POPULATIONS,
    hardware_metadata,
    write_json,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.vector_env.synchronous import SynchronousVectorEnv


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="reports/journal_extension_v2/smoke_test.json")
    args = parser.parse_args()
    mixed = [load_config(POPULATIONS[name]) for name in ("3d8a", "4d12a", "5d16a", "6d24a")]
    vector = SynchronousVectorEnv(mixed[1], 4, auto_reset=True, population_configs=mixed)
    reset = vector.reset([9100, 9101, 9102, 9103])
    observed = [
        (env.config.defenders.initial_active_count, env.config.attackers.episode_total)
        for env in vector.envs
    ]
    expected = [(3, 8), (4, 12), (5, 16), (6, 24)]
    if observed != expected:
        raise AssertionError(f"balanced population assignment failed: {observed}")
    active_y_spans = []
    for env in vector.envs:
        active_count = env.config.defenders.initial_active_count
        active_y = env._state.defenders.positions[:active_count, 1]
        expected_y = np.linspace(-36.0, 36.0, active_count, dtype=np.float32)
        if not np.allclose(active_y, expected_y, atol=0.051, rtol=0.0):
            raise AssertionError("active defenders are not spaced by active population size")
        inactive_y = env._state.defenders.positions[active_count:, 1]
        if not np.all(inactive_y == 0.0):
            raise AssertionError("inactive padded defenders must stay at the reserve center")
        active_y_spans.append(float(active_y[-1] - active_y[0]))
    actions = np.zeros((4, 8, 2), np.float32)
    transition = vector.step(actions)
    if transition.observations.shape != reset.observations.shape:
        raise AssertionError("mixed-population observation layout changed")
    if transition.states.shape != reset.states.shape:
        raise AssertionError("mixed-population centralized-state layout changed")
    vector.close()

    delayed = load_config("configs/journal_extension/ood_observation_delay.yaml")
    if delayed.sensor.observation_delay_steps != 2:
        raise AssertionError("observation-delay robustness config is not isolated")
    result = {
        "status": "PASS",
        "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
        "metadata": hardware_metadata(),
        "training_performed": False,
        "population_slots": observed,
        "active_defender_y_spans": active_y_spans,
        "observation_shape": list(reset.observations.shape),
        "state_shape": list(reset.states.shape),
        "observation_delay_steps": delayed.sensor.observation_delay_steps,
    }
    write_json(args.output, result)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
