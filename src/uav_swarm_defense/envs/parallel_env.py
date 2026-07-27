"""PettingZoo Parallel API UAV swarm-defense environment."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, ClassVar

import numpy as np
from gymnasium import spaces
from numpy.typing import NDArray
from pettingzoo import ParallelEnv

from uav_swarm_defense.actions.parser import ParsedActions, parse_actions
from uav_swarm_defense.actions.spaces import make_action_space
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.core.enums import DefenderRole
from uav_swarm_defense.envs.attacker_dynamics import update_attackers
from uav_swarm_defense.envs.communication import CommunicationChannel
from uav_swarm_defense.envs.dynamics import update_defenders
from uav_swarm_defense.envs.events import process_events
from uav_swarm_defense.envs.metrics import EpisodeMetrics
from uav_swarm_defense.envs.rendering import Renderer
from uav_swarm_defense.envs.rewards import compute_team_reward
from uav_swarm_defense.envs.sensing import SensingResult, sense
from uav_swarm_defense.envs.spawning import SpawnEvent, build_spawn_schedule, spawn_due
from uav_swarm_defense.envs.state import AttackerState, DefenderState, EpisodeState
from uav_swarm_defense.envs.termination import update_termination
from uav_swarm_defense.graph.builder import build_graph
from uav_swarm_defense.graph.data import HeterogeneousGraphData
from uav_swarm_defense.observations.builder import ObservationBuilder
from uav_swarm_defense.observations.centralized_state import build_centralized_state
from uav_swarm_defense.observations.spaces import make_observation_space


class UAVSwarmDefenseParallelEnv(ParallelEnv):
    """Fast fixed-agent multi-wave planar defense simulation."""

    metadata: ClassVar[dict[str, Any]] = {
        "name": "uav_swarm_defense_v0",
        "render_modes": [None, "human", "rgb_array"],
        "render_fps": 5,
        "is_parallelizable": True,
    }

    def __init__(
        self,
        config: EnvironmentConfig | str | Path,
        render_mode: str | None = None,
    ) -> None:
        self.config = load_config(config) if isinstance(config, (str, Path)) else config
        if render_mode not in self.metadata["render_modes"]:
            raise ValueError(f"unsupported render_mode {render_mode!r}")
        self.render_mode = render_mode
        self.possible_agents = [
            f"defender_{index}" for index in range(self.config.defenders.max_count)
        ]
        self.agents: list[str] = []
        self._action_space = make_action_space(self.config)
        self._observation_space = make_observation_space(self.config)
        self._observation_builder = ObservationBuilder(self.config)
        self._communication = CommunicationChannel(
            self.config.communication, self.config.defenders.max_count
        )
        self._renderer = Renderer(self.config, render_mode) if render_mode else None
        self._state = EpisodeState(
            DefenderState.allocate(self.config.defenders.max_count),
            AttackerState.allocate(self.config.attackers.max_count),
        )
        self._schedule: list[SpawnEvent] = []
        self._episode_seed = self.config.scenario.seed
        self._sensor_rng = np.random.default_rng(0)
        self._communication_rng = np.random.default_rng(0)
        self._attacker_rng = np.random.default_rng(0)
        self._track_age = np.zeros(
            (self.config.defenders.max_count, self.config.attackers.max_count), np.float32
        )
        self._last_sensing = self._empty_sensing()
        self._adjacency = np.zeros(
            (self.config.defenders.max_count, self.config.defenders.max_count), bool
        )
        self._messages_received = np.zeros(self.config.defenders.max_count, np.int32)
        self._metrics = EpisodeMetrics()
        self._last_graph: HeterogeneousGraphData | None = None

    @property
    def unwrapped(self) -> UAVSwarmDefenseParallelEnv:
        """Return this base environment for PettingZoo compatibility."""
        return self

    def observation_space(self, agent: str) -> spaces.Space:
        """Return the stable per-defender structured observation space."""
        if agent not in self.possible_agents:
            raise KeyError(agent)
        return self._observation_space

    def action_space(self, agent: str) -> spaces.Space:
        """Return the stable per-defender action space."""
        if agent not in self.possible_agents:
            raise KeyError(agent)
        return self._action_space

    def _empty_sensing(self) -> SensingResult:
        d, a = self.config.defenders.max_count, self.config.attackers.max_count
        return SensingResult(
            np.zeros((d, a), bool),
            np.zeros((d, a, 2), np.float32),
            np.zeros((d, a, 2), np.float32),
            np.zeros((d, a), np.float32),
            np.zeros((d, a), np.float32),
        )

    def reset(
        self, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
        """Initialize preallocated arrays and independent deterministic RNG streams."""
        del options
        self._episode_seed = self.config.scenario.seed if seed is None else int(seed)
        sequence = np.random.SeedSequence(self._episode_seed)
        scenario_seed, spawn_seed, sensor_seed, packet_seed, attacker_seed = sequence.spawn(5)
        scenario_rng = np.random.default_rng(scenario_seed)
        spawn_rng = np.random.default_rng(spawn_seed)
        self._sensor_rng = np.random.default_rng(sensor_seed)
        self._communication_rng = np.random.default_rng(packet_seed)
        self._attacker_rng = np.random.default_rng(attacker_seed)
        defenders = DefenderState.allocate(self.config.defenders.max_count)
        attackers = AttackerState.allocate(self.config.attackers.max_count)
        y_margin = min(4.0, 0.1 * (self.config.arena.y_max - self.config.arena.y_min))
        y = np.linspace(
            self.config.arena.y_min + y_margin,
            self.config.arena.y_max - y_margin,
            self.config.defenders.max_count,
            dtype=np.float32,
        )
        y += scenario_rng.uniform(-0.05, 0.05, y.size).astype(np.float32)
        defenders.positions[:, 0] = self.config.defenders.reserve_x
        defenders.positions[:, 1] = y
        active_count = self.config.defenders.initial_active_count
        defenders.active_mask[:active_count] = True
        defenders.role[:active_count] = int(DefenderRole.INTERCEPTOR)
        defenders.headings[:] = 0.0
        defenders.speeds[:active_count] = self.config.defenders.initial_speed
        defenders.velocities[:active_count, 0] = defenders.speeds[:active_count]
        defenders.energy[:] = self.config.defenders.initial_energy
        self._state = EpisodeState(defenders, attackers)
        self._schedule = build_spawn_schedule(self.config, spawn_rng)
        self._state.next_spawn_index, _ = spawn_due(
            attackers, self._schedule, 0, self._state.simulation_time
        )
        self._communication.reset()
        self._track_age.fill(0)
        self._metrics = EpisodeMetrics(
            total_attackers_scheduled=self.config.attackers.episode_total,
            total_attackers_spawned=int(np.count_nonzero(attackers.spawned_mask)),
        )
        self.agents = self.possible_agents.copy()
        self._refresh_perception()
        observations = self._observation_builder.build_all(
            self._state, self._last_sensing, self._adjacency
        )
        schedule = [event.to_dict() for event in self._schedule]
        infos = {
            agent: {
                "episode_seed": self._episode_seed,
                "scenario_stream_seed": int(scenario_seed.generate_state(1)[0]),
                "spawn_schedule": schedule,
                "active": bool(defenders.active_mask[index]),
            }
            for index, agent in enumerate(self.agents)
        }
        return observations, infos

    def _apply_deployment(self, parsed: ParsedActions) -> None:
        defenders = self._state.defenders
        for index, command in enumerate(parsed.deployment):
            if (
                command == 1
                and self.config.action.allow_activation
                and not defenders.active_mask[index]
                and defenders.energy[index] > self.config.defenders.activation_energy_cost
            ):
                if self.config.defenders.activation_delay_steps == 0:
                    defenders.active_mask[index] = True
                    defenders.role[index] = int(DefenderRole.INTERCEPTOR)
                    defenders.energy[index] -= self.config.defenders.activation_energy_cost
                    defenders.speeds[index] = self.config.defenders.initial_speed
                    self._metrics.activation_events += 1
                elif defenders.activation_timer[index] == 0:
                    defenders.activation_timer[index] = self.config.defenders.activation_delay_steps
            elif (
                command == 2
                and self.config.action.allow_return_to_reserve
                and defenders.active_mask[index]
            ):
                defenders.active_mask[index] = False
                defenders.role[index] = int(DefenderRole.RESERVE)
                defenders.speeds[index] = 0
                defenders.velocities[index] = 0
                self._metrics.reserve_return_events += 1
        pending = defenders.activation_timer > 0
        defenders.activation_timer[pending] -= 1
        ready = pending & (defenders.activation_timer == 0)
        if np.any(ready):
            defenders.active_mask[ready] = True
            defenders.role[ready] = int(DefenderRole.INTERCEPTOR)
            defenders.energy[ready] -= self.config.defenders.activation_energy_cost
            defenders.speeds[ready] = self.config.defenders.initial_speed
            self._metrics.activation_events += int(np.count_nonzero(ready))
        old_targets = defenders.assigned_target.copy()
        defenders.assigned_target[:] = parsed.target
        self._metrics.target_switch_count += int(
            np.count_nonzero((old_targets != parsed.target) & (old_targets >= 0))
        )

    def _refresh_perception(self) -> None:
        self._last_sensing = sense(
            self._state, self.config.sensor, self._sensor_rng, self._track_age
        )
        self._track_age = self._last_sensing.age
        self._adjacency, self._messages_received = self._communication.exchange(
            self._state.defenders, self._state.current_step, self._communication_rng
        )
        self._last_graph = build_graph(
            self._state,
            self.config,
            self._last_sensing.confidence,
            self._adjacency,
        )

    def step(
        self, actions: dict[str, Any]
    ) -> tuple[
        dict[str, Any],
        dict[str, float],
        dict[str, bool],
        dict[str, bool],
        dict[str, dict[str, Any]],
    ]:
        """Advance deployment, physics, events, rewards, metrics, and observations."""
        if not self.agents:
            raise RuntimeError("step() called after episode completion; call reset()")
        start = time.perf_counter()
        active_agents = self.agents.copy()
        parsed = parse_actions(actions, active_agents, self.config, self._state)
        self._apply_deployment(parsed)
        before_position = self._state.defenders.positions.copy()
        energy_used, boundary = update_defenders(
            self._state.defenders,
            parsed.motion,
            self.config.defenders,
            self.config.arena,
            self.config.simulation.dt,
        )
        update_attackers(self._state, self.config)
        self._state.current_step += 1
        self._state.simulation_time = self._state.current_step * self.config.simulation.dt
        self._state.next_spawn_index, spawned = spawn_due(
            self._state.attackers,
            self._schedule,
            self._state.next_spawn_index,
            self._state.simulation_time,
        )
        captured, penetrated, collisions = process_events(
            self._state,
            self.config.defenders.capture_radius,
            self.config.defenders.collision_radius,
            self.config.arena.defense_line_x,
        )
        active_defenders = int(np.count_nonzero(self._state.defenders.active_mask))
        components = compute_team_reward(
            self.config,
            int(captured.size),
            int(penetrated.size),
            active_defenders,
            energy_used,
            collisions,
            boundary,
            int(np.count_nonzero(parsed.corrected)),
        )
        self._state.cumulative_energy += energy_used
        self._state.cumulative_active_defender_time += active_defenders * self.config.simulation.dt
        self._metrics.total_attackers_spawned += int(spawned.size)
        self._metrics.interceptions += int(captured.size)
        self._metrics.penetrations += int(penetrated.size)
        self._metrics.collision_count += collisions
        self._metrics.boundary_violations += boundary
        self._metrics.observe_step(
            self.config.simulation.dt,
            active_defenders,
            int(np.count_nonzero(self._state.attackers.active_mask)),
            np.sum(np.linalg.norm(self._state.defenders.positions - before_position, axis=1)),
            energy_used,
        )
        assigned = self._state.defenders.assigned_target
        valid_assignments = assigned[assigned >= 0]
        if valid_assignments.size:
            _, counts = np.unique(valid_assignments, return_counts=True)
            self._metrics.target_assignment_conflicts += int(np.sum(np.maximum(counts - 1, 0)))
        self._refresh_perception()
        if self._last_graph is not None:
            self._metrics.graph_edge_density_sum += self._last_graph.metadata["edge_density"]
            self._metrics.graph_samples += 1
        update_termination(
            self._state, self.config.attackers.episode_total, self.config.simulation.max_steps
        )
        done = self._state.terminated or self._state.truncated
        observations = self._observation_builder.build_all(
            self._state, self._last_sensing, self._adjacency
        )
        rewards = {agent: float(components.total) for agent in active_agents}
        terminations = {agent: self._state.terminated for agent in active_agents}
        truncations = {agent: self._state.truncated for agent in active_agents}
        current_metrics = self.get_metrics()
        infos = {
            agent: {
                "reward_components": components.to_dict(),
                "active": bool(self._state.defenders.active_mask[index]),
                "energy": float(self._state.defenders.energy[index]),
                "assigned_target": int(self._state.defenders.assigned_target[index]),
                "visible_attackers": int(np.count_nonzero(self._last_sensing.visibility[index])),
                "messages_received": int(self._messages_received[index]),
                "invalid_action_corrected": bool(parsed.corrected[index]),
                "interception_count": int(captured.size),
                "penetration_count": int(penetrated.size),
                "current_metrics": current_metrics,
            }
            for index, agent in enumerate(active_agents)
        }
        elapsed = time.perf_counter() - start
        self._metrics.step_time_sum += elapsed
        self._metrics.maximum_step_time = max(self._metrics.maximum_step_time, elapsed)
        self._metrics.step_samples += 1
        if self.config.simulation.strict_debug:
            self._strict_check()
        if done:
            self.agents = []
        return observations, rewards, terminations, truncations, infos

    def _strict_check(self) -> None:
        arrays = (
            self._state.defenders.positions,
            self._state.defenders.velocities,
            self._state.defenders.energy,
            self._state.attackers.positions,
            self._state.attackers.velocities,
        )
        if not all(np.isfinite(array).all() for array in arrays):
            raise FloatingPointError("non-finite simulation state")
        if np.any(self._state.defenders.energy < 0):
            raise RuntimeError("negative defender energy")

    def state(self) -> NDArray[np.float32]:
        """Return the deterministic normalized centralized state."""
        return build_centralized_state(self._state, self.config)

    def graph(self) -> HeterogeneousGraphData:
        """Return the latest reachability-aware heterogeneous graph."""
        if self._last_graph is None:
            self._last_graph = build_graph(self._state, self.config)
        return self._last_graph

    def get_spawn_schedule(self) -> list[dict[str, int | float | str]]:
        """Return a replayable copy of the episode schedule."""
        return [event.to_dict() for event in self._schedule]

    def export_scenario(self) -> dict[str, Any]:
        """Export seed, initial/current defenders, and stable spawn definitions."""
        return {
            "schema_version": self.config.schema_version,
            "episode_seed": self._episode_seed,
            "defender_positions": self._state.defenders.positions.tolist(),
            "defender_active": self._state.defenders.active_mask.tolist(),
            "spawn_schedule": self.get_spawn_schedule(),
        }

    def get_metrics(self) -> dict[str, Any]:
        """Return JSON-serializable episode metrics."""
        return self._metrics.to_dict(self._communication.stats)

    def render(self) -> NDArray[np.uint8] | None:
        """Render the configured human or RGB-array frame."""
        if self._renderer is None:
            return None
        return self._renderer.render(self._state)

    def close(self) -> None:
        """Release optional renderer resources."""
        if self._renderer is not None:
            self._renderer.close()
