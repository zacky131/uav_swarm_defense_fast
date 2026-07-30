"""Observable Hungarian teacher tests."""

from __future__ import annotations

import numpy as np

from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.hierarchy.teacher_assignment import (
    HungarianTeacherConfig,
    ObservableHungarianTeacher,
)


def test_hungarian_teacher_is_deterministic() -> None:
    env = UAVSwarmDefenseParallelEnv("configs/stage4b/hungarian_teacher_curriculum.yaml")
    env.reset(seed=8100)
    teacher = ObservableHungarianTeacher(HungarianTeacherConfig())
    first = teacher.select_targets(env)
    second = teacher.select_targets(env)
    assert np.array_equal(first, second)
    env.close()


def test_teacher_uses_no_target_only_without_valid_target() -> None:
    env = UAVSwarmDefenseParallelEnv("configs/stage4b/hungarian_teacher_curriculum.yaml")
    env.reset(seed=8101)
    teacher = ObservableHungarianTeacher(HungarianTeacherConfig())
    assigned = teacher.select_targets(env)
    assert np.all(assigned[env.active_defender_mask()] >= 0)
    env._state.attackers.active_mask[:] = False
    env._refresh_perception()
    assert np.all(teacher.select_targets(env) == -1)
    env.close()


def test_teacher_respects_hidden_target_mask() -> None:
    env = UAVSwarmDefenseParallelEnv("configs/stage4b/hungarian_teacher_curriculum.yaml")
    env.reset(seed=8102)
    env._last_sensing.visibility[:, 0] = False
    assigned = ObservableHungarianTeacher(HungarianTeacherConfig()).select_targets(env)
    assert not np.any(assigned == 0)
    env.close()
