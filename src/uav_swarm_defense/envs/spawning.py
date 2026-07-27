"""Deterministic stable-slot attacker spawn scheduling."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.core.enums import AttackerStrategyId
from uav_swarm_defense.envs.state import AttackerState

STRATEGY_IDS = {
    "direct": AttackerStrategyId.DIRECT,
    "reactive": AttackerStrategyId.REACTIVE,
    "apollonius_approx": AttackerStrategyId.APOLLONIUS_APPROX,
    "coordinated_split": AttackerStrategyId.COORDINATED_SPLIT,
}


@dataclass(frozen=True)
class SpawnEvent:
    """Fully specified spawn event suitable for replay."""

    slot: int
    time: float
    x: float
    y: float
    speed: float
    strategy: str
    group_id: int

    def to_dict(self) -> dict[str, int | float | str]:
        """Return a JSON-serializable representation."""
        return asdict(self)


def build_spawn_schedule(config: EnvironmentConfig, rng: np.random.Generator) -> list[SpawnEvent]:
    """Precompute a deterministic schedule using only the supplied RNG."""
    spawn, attacker = config.spawn, config.attackers
    total = attacker.episode_total
    descriptors: list[tuple[float, str, int, float | None]] = []
    if spawn.mode == "fixed_schedule":
        descriptors = [(x.time, x.strategy, x.group_id, x.y) for x in spawn.fixed]
    elif spawn.mode == "uniform":
        times = np.sort(rng.uniform(spawn.start_time, spawn.end_time, total))
        descriptors = [(float(t), attacker.strategy, i, None) for i, t in enumerate(times)]
    elif spawn.mode == "poisson":
        intervals = rng.exponential(1.0 / spawn.poisson_rate, total)
        times = spawn.start_time + np.cumsum(intervals)
        descriptors = [(float(t), attacker.strategy, i, None) for i, t in enumerate(times)]
    else:
        for wave in spawn.waves:
            times = (
                np.array([wave.start_time], dtype=float)
                if wave.count == 1
                else np.linspace(wave.start_time, wave.start_time + wave.duration, wave.count)
            )
            descriptors.extend(
                (float(t), wave.strategy, index % wave.group_count, None)
                for index, t in enumerate(times)
            )
        descriptors.sort(key=lambda item: item[0])
    schedule: list[SpawnEvent] = []
    used_y: list[float] = []
    for slot, (time, strategy, group, fixed_y) in enumerate(descriptors):
        if strategy not in STRATEGY_IDS:
            raise ValueError(f"unknown spawn strategy {strategy!r}")
        y = float(fixed_y) if fixed_y is not None else float(rng.uniform(spawn.y_min, spawn.y_max))
        for _ in range(30):
            simultaneous = [
                old_y
                for old_y, event in zip(used_y, schedule, strict=True)
                if abs(event.time - time) < config.simulation.dt
            ]
            if all(abs(y - old_y) >= spawn.minimum_separation for old_y in simultaneous):
                break
            y = float(rng.uniform(spawn.y_min, spawn.y_max))
        used_y.append(y)
        schedule.append(
            SpawnEvent(
                slot,
                time,
                float(rng.uniform(spawn.spawn_x_min, spawn.spawn_x_max)),
                y,
                float(rng.uniform(attacker.min_speed, attacker.max_speed)),
                strategy,
                group,
            )
        )
    return schedule


def spawn_due(
    state: AttackerState,
    schedule: list[SpawnEvent],
    next_index: int,
    simulation_time: float,
) -> tuple[int, NDArray[np.int64]]:
    """Materialize all schedule entries due at the current simulation time."""
    spawned: list[int] = []
    while next_index < len(schedule) and schedule[next_index].time <= simulation_time + 1e-8:
        event = schedule[next_index]
        slot = event.slot
        state.positions[slot] = (event.x, event.y)
        state.speeds[slot] = event.speed
        state.headings[slot] = np.pi
        state.velocities[slot] = (-event.speed, 0.0)
        state.spawned_mask[slot] = True
        state.active_mask[slot] = True
        state.strategy_id[slot] = int(STRATEGY_IDS[event.strategy])
        state.spawn_time[slot] = event.time
        state.group_id[slot] = event.group_id
        state.penetration_y[slot] = event.y
        spawned.append(slot)
        next_index += 1
    return next_index, np.asarray(spawned, dtype=np.int64)
