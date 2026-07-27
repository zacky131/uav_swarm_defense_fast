"""Validate PettingZoo compliance, containment, finiteness, and determinism."""

from __future__ import annotations

import argparse
import sys
from typing import Any

import numpy as np
from pettingzoo.test import parallel_api_test

from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.policies.random_policy import RandomPolicy


def _finite(value: Any) -> bool:
    if isinstance(value, dict):
        return all(_finite(item) for item in value.values())
    return bool(np.isfinite(np.asarray(value)).all())


def _equal(first: Any, second: Any) -> bool:
    if isinstance(first, dict):
        return first.keys() == second.keys() and all(
            _equal(first[key], second[key]) for key in first
        )
    return bool(np.array_equal(first, second))


def validate(config_path: str) -> list[str]:
    """Run all environment checks and return human-readable passed checks."""
    passed: list[str] = []
    env = UAVSwarmDefenseParallelEnv(config_path)
    parallel_api_test(env, num_cycles=100)
    passed.append("PettingZoo Parallel API")
    observations, _ = env.reset(seed=123)
    if not all(env.observation_space(agent).contains(observations[agent]) for agent in env.agents):
        raise AssertionError("observation not contained by declared space")
    passed.append("observation containment")
    first = observations
    second, _ = env.reset(seed=123)
    if not _equal(first, second) or not np.array_equal(env.state(), env.state()):
        raise AssertionError("deterministic reset failed")
    passed.append("deterministic reset")
    observations, _ = env.reset(seed=124)
    policy = RandomPolicy()
    rng = np.random.default_rng(124)
    steps = 0
    while env.agents and steps < 1000:
        actions = policy.act(env, observations, rng)
        observations, rewards, _, _, _ = env.step(actions)
        if not _finite(observations) or not _finite(rewards) or not _finite(env.state()):
            raise AssertionError("non-finite rollout value")
        steps += 1
    passed.append(f"finite random rollout ({steps} steps)")
    env.close()
    return passed


def main() -> int:
    """CLI entry point returning nonzero on validation failure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    try:
        passed = validate(args.config)
    except Exception as error:
        print(f"FAIL: {type(error).__name__}: {error}", file=sys.stderr)
        return 1
    print("UAV Swarm Defense validation: PASS")
    for check in passed:
        print(f"  ✓ {check}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
