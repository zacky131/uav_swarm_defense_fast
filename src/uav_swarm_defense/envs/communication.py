"""Deterministic communication topology and delayed lossy message queue."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import CommunicationConfig
from uav_swarm_defense.core.geometry import pairwise_distances
from uav_swarm_defense.envs.state import DefenderState


@dataclass
class CommunicationStats:
    """Cumulative accounting for the communication channel."""

    attempted: int = 0
    delivered: int = 0
    dropped: int = 0
    floats_transmitted: int = 0
    degree_sum: float = 0.0
    samples: int = 0


class CommunicationChannel:
    """Environment-owned communication queue with reproducible packet loss."""

    def __init__(self, config: CommunicationConfig, count: int) -> None:
        self.config = config
        self.count = count
        self.queue: list[tuple[int, int, int]] = []
        self.stats = CommunicationStats()

    def reset(self) -> None:
        """Clear all queued messages and accounting."""
        self.queue.clear()
        self.stats = CommunicationStats()

    def adjacency(self, defenders: DefenderState) -> NDArray[np.bool_]:
        """Return deterministic directed links for the configured topology."""
        active = defenders.active_mask
        distances = pairwise_distances(defenders.positions, defenders.positions)
        valid = active[:, None] & active[None, :] & ~np.eye(self.count, dtype=bool)
        mode = self.config.mode
        if mode == "none":
            return np.zeros_like(valid)
        if mode == "fully_connected":
            return valid
        if mode == "range_limited":
            return valid & (distances <= self.config.range)
        result = np.zeros_like(valid)
        for source in range(self.count):
            candidates = np.flatnonzero(valid[source])
            order = candidates[np.argsort(distances[source, candidates], kind="stable")]
            result[source, order[: self.config.top_k]] = True
        return result

    def exchange(
        self,
        defenders: DefenderState,
        step: int,
        rng: np.random.Generator,
    ) -> tuple[NDArray[np.bool_], NDArray[np.int32]]:
        """Enqueue topology messages, apply loss, and deliver messages due this step."""
        adjacency = self.adjacency(defenders)
        links = np.argwhere(adjacency)
        capped: list[tuple[int, int]] = []
        for source in range(self.count):
            receivers = links[links[:, 0] == source, 1][: self.config.max_messages_per_defender]
            capped.extend((source, int(receiver)) for receiver in receivers)
        self.stats.attempted += len(capped)
        self.stats.degree_sum += float(np.sum(adjacency)) / max(self.count, 1)
        self.stats.samples += 1
        for source, receiver in capped:
            if rng.random() < self.config.packet_loss_probability:
                self.stats.dropped += 1
            else:
                self.queue.append((step + self.config.delay_steps, source, receiver))
        received = np.zeros(self.count, np.int32)
        remaining: list[tuple[int, int, int]] = []
        for delivery_step, _source, receiver in self.queue:
            if delivery_step <= step:
                received[receiver] += 1
                self.stats.delivered += 1
                self.stats.floats_transmitted += 8
            else:
                remaining.append((delivery_step, _source, receiver))
        self.queue = remaining
        return adjacency, received
