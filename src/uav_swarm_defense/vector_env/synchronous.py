"""Single-process synchronous vectorization with correct final-state handling."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.oracle_features import (
    inject_oracle_reachability_features,
)
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.vector_env.batch_adapter import action_array_to_dict


@dataclass(frozen=True)
class BatchedReset:
    """Vector reset arrays."""

    observations: NDArray[np.float32]
    states: NDArray[np.float32]
    active_masks: NDArray[np.float32]
    infos: list[dict[str, dict[str, Any]]]


@dataclass(frozen=True)
class BatchedStep:
    """Vector transition and preserved pre-reset terminal data."""

    observations: NDArray[np.float32]
    states: NDArray[np.float32]
    rewards: NDArray[np.float32]
    terminated: NDArray[np.float32]
    truncated: NDArray[np.float32]
    active_masks: NDArray[np.float32]
    final_observations: NDArray[np.float32]
    final_states: NDArray[np.float32]
    episode_metrics: list[dict[str, Any] | None]
    infos: list[dict[str, dict[str, Any]]]


class SynchronousVectorEnv:
    """Synchronously step independent fixed-agent environment instances."""

    def __init__(
        self,
        config: EnvironmentConfig | str | Path,
        num_envs: int,
        auto_reset: bool = True,
        oracle_reachability_features: bool = False,
    ) -> None:
        if num_envs <= 0:
            raise ValueError("num_envs must be positive")
        self.envs = [UAVSwarmDefenseParallelEnv(config) for _ in range(num_envs)]
        self.num_envs = num_envs
        self.auto_reset = auto_reset
        self.oracle_reachability_features = oracle_reachability_features
        self.agents = self.envs[0].possible_agents
        self.num_agents = len(self.agents)
        self.adapter = ObservationAdapter(self.envs[0].observation_space(self.agents[0]))
        self._next_seeds = [0] * num_envs

    def _flatten(
        self,
        env: UAVSwarmDefenseParallelEnv,
        observations: dict[str, dict[str, Any]],
    ) -> NDArray[np.float32]:
        flat = self.adapter.flatten_agents(observations, self.agents)
        if self.oracle_reachability_features:
            flat = inject_oracle_reachability_features(flat, env, self.adapter)
        return flat

    def _active(self, env: UAVSwarmDefenseParallelEnv) -> NDArray[np.float32]:
        return env.active_defender_mask().astype(np.float32)

    def reset(self, seeds: list[int] | None = None) -> BatchedReset:
        """Reset every environment with independent explicit seeds."""
        if seeds is None:
            seeds = list(range(self.num_envs))
        if len(seeds) != self.num_envs:
            raise ValueError("seeds must contain one value per environment")
        observations: list[dict[str, dict[str, Any]]] = []
        infos: list[dict[str, dict[str, Any]]] = []
        for index, (env, seed) in enumerate(zip(self.envs, seeds, strict=True)):
            obs, info = env.reset(seed=int(seed))
            observations.append(obs)
            infos.append(info)
            self._next_seeds[index] = int(seed) + 1_000_003
        return BatchedReset(
            np.stack(
                [
                    self._flatten(env, observation)
                    for env, observation in zip(self.envs, observations, strict=True)
                ]
            ),
            np.stack([env.state() for env in self.envs]).astype(np.float32),
            np.stack([self._active(env) for env in self.envs]),
            infos,
        )

    def step(self, actions: NDArray[np.floating]) -> BatchedStep:
        """Step all environments and auto-reset only completed episodes."""
        array = np.asarray(actions, dtype=np.float32)
        expected = (self.num_envs, self.num_agents, 2)
        if array.shape != expected:
            raise ValueError(f"actions have shape {array.shape}, expected {expected}")
        next_observations: list[dict[str, dict[str, Any]]] = []
        infos: list[dict[str, dict[str, Any]]] = []
        rewards = np.zeros((self.num_envs, self.num_agents), np.float32)
        terminated = np.zeros_like(rewards)
        truncated = np.zeros_like(rewards)
        final_observations = np.zeros(
            (self.num_envs, self.num_agents, self.adapter.flat_dim), np.float32
        )
        final_states: list[NDArray[np.float32]] = []
        metrics: list[dict[str, Any] | None] = []
        for index, env in enumerate(self.envs):
            obs, reward, term, trunc, info = env.step(
                action_array_to_dict(array[index], self.agents)
            )
            final_observations[index] = self._flatten(env, obs)
            final_states.append(env.state())
            rewards[index] = [reward[agent] for agent in self.agents]
            terminated[index] = [term[agent] for agent in self.agents]
            truncated[index] = [trunc[agent] for agent in self.agents]
            done = bool(np.all(np.maximum(terminated[index], truncated[index])))
            metrics.append(env.get_metrics() if done else None)
            if done and self.auto_reset:
                obs, reset_info = env.reset(seed=self._next_seeds[index])
                self._next_seeds[index] += 1_000_003
                info = reset_info
            next_observations.append(obs)
            infos.append(info)
        return BatchedStep(
            np.stack(
                [
                    self._flatten(env, observation)
                    for env, observation in zip(self.envs, next_observations, strict=True)
                ]
            ),
            np.stack([env.state() for env in self.envs]).astype(np.float32),
            rewards,
            terminated,
            truncated,
            np.stack([self._active(env) for env in self.envs]),
            final_observations,
            np.stack(final_states).astype(np.float32),
            metrics,
            infos,
        )

    def close(self) -> None:
        """Close every underlying environment."""
        for env in self.envs:
            env.close()
