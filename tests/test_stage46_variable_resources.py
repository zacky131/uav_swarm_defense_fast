"""Variable-resource mask and defender-event regression tests."""

from __future__ import annotations

import numpy as np

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.variable_resources import (
    ResourceEvent,
    apply_resource_event,
    environment_for_resource_case,
)
from uav_swarm_defense.policies.switching_assignment import (
    SwitchingAwareAssignmentPolicy,
)


def _variable_environment(active: int = 3) -> UAVSwarmDefenseParallelEnv:
    config = environment_for_resource_case(
        load_config("configs/stage2/stage4_penalty_low.yaml"),
        maximum_defenders=8,
        maximum_attackers=40,
        active_defenders=active,
        scheduled_attackers=8,
        name="stage46_test",
    )
    return UAVSwarmDefenseParallelEnv(config)


def test_variable_active_defender_masks_keep_fixed_capacity() -> None:
    env = _variable_environment(active=3)
    observations, _ = env.reset(seed=5)
    mask = env.active_defender_mask()
    assert mask.shape == (8,)
    assert np.array_equal(mask, [True, True, True, False, False, False, False, False])
    assert len(observations) == 8
    assert observations["defender_7"]["ego"][8] == 0.0
    env.close()


def test_defender_failure_triggers_switching_reassignment() -> None:
    env = _variable_environment(active=3)
    env.reset(seed=7)
    defenders = env._state.defenders
    attackers = env._state.attackers
    attackers.active_mask[:] = False
    attackers.active_mask[0] = True
    attackers.positions[0] = defenders.positions[0] + np.asarray([5.0, 0.0], np.float32)
    env._last_sensing.visibility[:] = False
    env._last_sensing.visibility[:3, 0] = True
    policy = SwitchingAwareAssignmentPolicy()
    before = policy.select_targets(env)
    assigned = int(np.flatnonzero(before == 0)[0])
    assert apply_resource_event(env, ResourceEvent(0, "failure", assigned))
    env._last_sensing.visibility[:3, 0] = True
    after = policy.select_targets(env)
    assert after[assigned] == -1
    assert np.any(after[env.active_defender_mask()] == 0)
    env.close()


def test_late_reserve_activation_preserves_alive_mask() -> None:
    env = _variable_environment(active=3)
    env.reset(seed=9)
    event = ResourceEvent(100, "reserve_activation", 3)
    assert apply_resource_event(env, event)
    assert env.active_defender_mask()[3]
    assert env._state.defenders.alive_mask[3]
    assert not apply_resource_event(env, event)
    env.close()
