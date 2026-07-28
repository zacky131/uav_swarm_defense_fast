"""Threshold-crossing schedules for rollout-granularity training."""

from __future__ import annotations

from dataclasses import dataclass


def next_threshold(global_step: int, interval: int) -> int:
    """Return the smallest positive interval boundary after ``global_step``."""
    if global_step < 0 or interval <= 0:
        raise ValueError("global_step must be non-negative and interval must be positive")
    return (global_step // interval + 1) * interval


@dataclass
class TrainingSchedule:
    """Persistent evaluation/checkpoint thresholds and PPO update count."""

    next_evaluation_step: int
    next_checkpoint_step: int
    update_index: int = 0

    @classmethod
    def fresh(cls, evaluation_interval: int, checkpoint_interval: int) -> TrainingSchedule:
        """Create a schedule for a new run."""
        return cls(evaluation_interval, checkpoint_interval)

    @classmethod
    def restore(
        cls,
        state: dict[str, int] | None,
        global_step: int,
        evaluation_interval: int,
        checkpoint_interval: int,
    ) -> TrainingSchedule:
        """Restore schema-2.1 state or safely migrate an older checkpoint."""
        if state is None:
            return cls(
                next_threshold(global_step, evaluation_interval),
                next_threshold(global_step, checkpoint_interval),
                0,
            )
        schedule = cls(
            int(state["next_evaluation_step"]),
            int(state["next_checkpoint_step"]),
            int(state["update_index"]),
        )
        if (
            schedule.next_evaluation_step <= global_step
            or schedule.next_checkpoint_step <= global_step
            or schedule.update_index < 0
        ):
            raise ValueError("checkpoint contains invalid training schedule state")
        return schedule

    def evaluation_due(self, global_step: int, interval: int) -> bool:
        """Advance crossed evaluation thresholds and report whether one was crossed."""
        due = global_step >= self.next_evaluation_step
        while self.next_evaluation_step <= global_step:
            self.next_evaluation_step += interval
        return due

    def checkpoint_due(self, global_step: int, interval: int) -> bool:
        """Advance crossed checkpoint thresholds and report whether one was crossed."""
        due = global_step >= self.next_checkpoint_step
        while self.next_checkpoint_step <= global_step:
            self.next_checkpoint_step += interval
        return due

    def to_dict(self) -> dict[str, int]:
        """Return checkpoint-safe schedule state."""
        return {
            "next_evaluation_step": self.next_evaluation_step,
            "next_checkpoint_step": self.next_checkpoint_step,
            "update_index": self.update_index,
        }
