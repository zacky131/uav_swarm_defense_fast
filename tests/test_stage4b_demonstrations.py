"""Assignment demonstration schema and determinism tests."""

from __future__ import annotations

import numpy as np

from uav_swarm_defense.hierarchy.demonstrations import AssignmentDemonstrations


def _dataset() -> AssignmentDemonstrations:
    return AssignmentDemonstrations(
        observations=np.arange(24, dtype=np.float32).reshape(3, 8),
        target_masks=np.asarray(
            [[True, False, False], [False, True, False], [False, False, True]]
        ),
        teacher_targets=np.asarray([0, 1, 2], np.int64),
        previous_targets=np.asarray([2, 0, 1], np.int64),
        assignment_age=np.asarray([0.0, 0.5, 1.0], np.float32),
        teacher_costs=np.asarray(
            [[0.1, 1e6, 1e6], [1e6, 0.2, 1e6], [1e6, 1e6, 0.0]],
            np.float32,
        ),
        episode_seeds=np.asarray([1, 1, 2], np.int64),
        scenario_ids=np.asarray(["small", "small", "small"]),
        defender_ids=np.asarray([0, 1, 0], np.int64),
    )


def test_demonstration_schema_round_trip(tmp_path) -> None:
    source = _dataset()
    path = tmp_path / "dataset.npz"
    source.save(path)
    loaded = AssignmentDemonstrations.load(path)
    assert loaded.digest() == source.digest()
    assert np.array_equal(loaded.target_masks, source.target_masks)


def test_small_dataset_regeneration_is_deterministic() -> None:
    assert _dataset().digest() == _dataset().digest()
