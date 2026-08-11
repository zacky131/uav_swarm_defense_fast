"""Unambiguous collision and boundary contact accounting."""

import numpy as np

from uav_swarm_defense.envs.contact_metrics import ContactTracker


def _pairs(*pairs: tuple[int, int]) -> np.ndarray:
    return np.asarray(pairs, dtype=np.int64).reshape(-1, 2)


def test_persistent_contact_is_one_event_and_multiple_pair_steps() -> None:
    tracker = ContactTracker()
    first = tracker.observe(_pairs((0, 1)), np.zeros(3, bool))
    second = tracker.observe(_pairs((1, 0)), np.zeros(3, bool))
    assert (first.unique_collision_events, first.collision_pair_steps) == (1, 1)
    assert (second.unique_collision_events, second.collision_pair_steps) == (0, 1)


def test_separation_and_recontact_are_two_events() -> None:
    tracker = ContactTracker()
    assert tracker.observe(_pairs((0, 1)), np.zeros(2, bool)).unique_collision_events == 1
    assert tracker.observe(_pairs(), np.zeros(2, bool)).collision_pair_steps == 0
    assert tracker.observe(_pairs((0, 1)), np.zeros(2, bool)).unique_collision_events == 1


def test_multiple_pairs_are_canonical_and_not_double_counted() -> None:
    tracker = ContactTracker()
    counts = tracker.observe(_pairs((0, 1), (2, 0), (1, 0)), np.zeros(3, bool))
    assert counts.unique_collision_events == 2
    assert counts.collision_pair_steps == 2


def test_boundary_entries_and_violation_steps_are_distinct() -> None:
    tracker = ContactTracker()
    first = tracker.observe(_pairs(), np.asarray([True, True, False]))
    second = tracker.observe(_pairs(), np.asarray([True, False, False]))
    third = tracker.observe(_pairs(), np.asarray([True, True, False]))
    assert (first.boundary_entry_events, first.boundary_violation_steps) == (2, 2)
    assert (second.boundary_entry_events, second.boundary_violation_steps) == (0, 1)
    assert (third.boundary_entry_events, third.boundary_violation_steps) == (1, 2)


def test_episode_reset_clears_contact_state() -> None:
    tracker = ContactTracker()
    tracker.observe(_pairs((0, 1)), np.asarray([True, False]))
    tracker.reset()
    counts = tracker.observe(_pairs((0, 1)), np.asarray([True, False]))
    assert counts.unique_collision_events == 1
    assert counts.boundary_entry_events == 1
