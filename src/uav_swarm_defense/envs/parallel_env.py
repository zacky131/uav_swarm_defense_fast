"""PettingZoo Parallel API UAV swarm-defense environment."""

from __future__ import annotations

import time
from collections import deque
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
from uav_swarm_defense.envs.contact_metrics import ContactTracker
from uav_swarm_defense.envs.dynamics import update_defenders_with_boundary_mask
from uav_swarm_defense.envs.events import process_events
from uav_swarm_defense.envs.metrics import EpisodeMetrics, count_target_conflicts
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
        self._sensing_delay_buffer: deque[SensingResult] = deque()
        self._adjacency = np.zeros(
            (self.config.defenders.max_count, self.config.defenders.max_count), bool
        )
        self._messages_received = np.zeros(self.config.defenders.max_count, np.int32)
        self._metrics = EpisodeMetrics()
        self._contact_tracker = ContactTracker()
        self._last_graph: HeterogeneousGraphData | None = None
        self._rng_stream_seeds: dict[str, int] = {}
        self._initial_snapshot: dict[str, Any] = {}
        self._relation_rng = np.random.default_rng(0)
        self._relation_incumbent = np.full((2, self.config.defenders.max_count), -1, np.int64)
        self._relation_selected_at = np.zeros((2, self.config.defenders.max_count), np.int64)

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
        self._rng_stream_seeds = {
            "scenario": int(scenario_seed.generate_state(1)[0]),
            "spawn": int(spawn_seed.generate_state(1)[0]),
            "sensor": int(sensor_seed.generate_state(1)[0]),
            "packet_loss": int(packet_seed.generate_state(1)[0]),
            "attacker_behavior": int(attacker_seed.generate_state(1)[0]),
        }
        scenario_rng = np.random.default_rng(scenario_seed)
        # Separate stream so existing scenario, sensor, and attacker streams are unchanged.
        self._relation_rng = np.random.default_rng(
            np.random.SeedSequence([self._episode_seed, 0x5EED])
        )
        self._relation_incumbent.fill(-1)
        self._relation_selected_at.fill(0)
        spawn_rng = np.random.default_rng(spawn_seed)
        self._sensor_rng = np.random.default_rng(sensor_seed)
        self._communication_rng = np.random.default_rng(packet_seed)
        self._attacker_rng = np.random.default_rng(attacker_seed)
        defenders = DefenderState.allocate(self.config.defenders.max_count)
        attackers = AttackerState.allocate(self.config.attackers.max_count)
        active_count = self.config.defenders.initial_active_count
        y_margin = min(4.0, 0.1 * (self.config.arena.y_max - self.config.arena.y_min))
        y = np.full(
            self.config.defenders.max_count,
            0.5 * (self.config.arena.y_min + self.config.arena.y_max),
            dtype=np.float32,
        )
        active_y = np.linspace(
            self.config.arena.y_min + y_margin,
            self.config.arena.y_max - y_margin,
            active_count,
            dtype=np.float32,
        )
        if active_count == 1:
            active_y[0] = 0.5 * (self.config.arena.y_min + self.config.arena.y_max)
        active_y += scenario_rng.uniform(-0.05, 0.05, active_count).astype(np.float32)
        y[:active_count] = active_y
        defenders.positions[:, 0] = self.config.defenders.reserve_x
        defenders.positions[:, 1] = y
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
        self._contact_tracker.reset()
        self._track_age.fill(0)
        self._sensing_delay_buffer.clear()
        self._metrics = EpisodeMetrics(
            total_attackers_scheduled=self.config.attackers.episode_total,
            total_attackers_spawned=int(np.count_nonzero(attackers.spawned_mask)),
            interceptions_by_defender=[0] * self.config.defenders.max_count,
            support_events_by_defender=[0] * self.config.defenders.max_count,
        )
        self._initial_snapshot = {
            "defender_positions": defenders.positions.copy(),
            "defender_headings": defenders.headings.copy(),
            "defender_speeds": defenders.speeds.copy(),
            "defender_energy": defenders.energy.copy(),
            "defender_active_mask": defenders.active_mask.copy(),
        }
        self.agents = self.possible_agents.copy()
        self._refresh_perception()
        observations = self._persistent_relations(
            self._observation_builder.build_all(self._state, self._last_sensing, self._adjacency)
        )
        schedule = [event.to_dict() for event in self._schedule]
        infos = {
            agent: {
                "episode_seed": self._episode_seed,
                "scenario_stream_seed": self._rng_stream_seeds["scenario"],
                "spawn_schedule": schedule,
                "active": bool(defenders.active_mask[index]),
            }
            for index, agent in enumerate(self.agents)
        }
        return observations, infos

    def _apply_deployment(self, parsed: ParsedActions) -> None:
        """Apply deployment commands using complete-transition delay semantics.

        A delay of ``k`` leaves a requested defender inactive for the next
        ``k`` complete transitions and activates it before action processing on
        the following transition.
        """
        defenders = self._state.defenders
        pending = defenders.activation_timer > 0
        defenders.activation_timer[pending] -= 1
        ready = pending & (defenders.activation_timer == 0)
        affordable = defenders.energy >= self.config.defenders.activation_energy_cost
        activate = ready & affordable & ~defenders.active_mask
        if np.any(activate):
            defenders.active_mask[activate] = True
            defenders.role[activate] = int(DefenderRole.INTERCEPTOR)
            defenders.energy[activate] -= self.config.defenders.activation_energy_cost
            defenders.speeds[activate] = self.config.defenders.initial_speed
            self._metrics.activation_events += int(np.count_nonzero(activate))
        for index, command in enumerate(parsed.deployment):
            if (
                command == 1
                and self.config.action.allow_activation
                and not defenders.active_mask[index]
                and defenders.activation_timer[index] == 0
                and defenders.energy[index] >= self.config.defenders.activation_energy_cost
            ):
                if self.config.defenders.activation_delay_steps == 0:
                    defenders.active_mask[index] = True
                    defenders.role[index] = int(DefenderRole.INTERCEPTOR)
                    defenders.energy[index] -= self.config.defenders.activation_energy_cost
                    defenders.speeds[index] = self.config.defenders.initial_speed
                    self._metrics.activation_events += 1
                else:
                    defenders.activation_timer[index] = (
                        self.config.defenders.activation_delay_steps + 1
                    )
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
        old_targets = defenders.assigned_target.copy()
        defenders.assigned_target[:] = parsed.target
        role_updates = parsed.role >= 0
        defenders.role[role_updates] = parsed.role[role_updates]
        self._metrics.target_switch_count += int(
            np.count_nonzero((old_targets != parsed.target) & (old_targets >= 0))
        )

    def _refresh_perception(self) -> None:
        current_sensing = sense(self._state, self.config.sensor, self._sensor_rng, self._track_age)
        self._track_age = current_sensing.age
        self._sensing_delay_buffer.append(current_sensing)
        delay = self.config.sensor.observation_delay_steps
        self._last_sensing = (
            self._sensing_delay_buffer.popleft()
            if len(self._sensing_delay_buffer) > delay
            else self._empty_sensing()
        )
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
        energy_used, boundary_mask = update_defenders_with_boundary_mask(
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
        events = process_events(
            self._state,
            self.config.defenders.capture_radius,
            self.config.defenders.collision_radius,
            self.config.arena.defense_line_x,
            self.config.defenders.capture_support_radius,
        )
        captured = events.captured_attacker_indices
        penetrated = events.penetrated_attacker_indices
        collisions = events.collision_count
        contact_counts = self._contact_tracker.observe(events.collision_pairs, boundary_mask)
        active_defenders = int(np.count_nonzero(self._state.defenders.active_mask))
        components = compute_team_reward(
            self.config,
            int(captured.size),
            int(penetrated.size),
            active_defenders,
            energy_used,
            collisions,
            contact_counts.boundary_violation_steps,
            int(np.count_nonzero(parsed.corrected)),
        )
        self._state.cumulative_energy += energy_used
        self._state.cumulative_active_defender_time += active_defenders * self.config.simulation.dt
        self._metrics.total_attackers_spawned += int(spawned.size)
        self._metrics.interceptions += int(captured.size)
        self._metrics.interception_time_sum += int(captured.size) * self._state.simulation_time
        self._metrics.penetrations += int(penetrated.size)
        self._metrics.unique_collision_events += contact_counts.unique_collision_events
        self._metrics.collision_pair_steps += contact_counts.collision_pair_steps
        self._metrics.collision_contact_time_seconds += (
            contact_counts.collision_pair_steps * self.config.simulation.dt
        )
        self._metrics.episodes_with_collision = int(
            self._metrics.episodes_with_collision > 0 or contact_counts.collision_pair_steps > 0
        )
        self._metrics.boundary_entry_events += contact_counts.boundary_entry_events
        self._metrics.boundary_violation_steps += contact_counts.boundary_violation_steps
        self._metrics.boundary_contact_time_seconds += (
            contact_counts.boundary_violation_steps * self.config.simulation.dt
        )
        # Stage 2 compatibility: these aliases counted occupied pair/entity steps.
        self._metrics.collision_count += contact_counts.collision_pair_steps
        self._metrics.boundary_violations += contact_counts.boundary_violation_steps
        for capturer in events.capturing_defender_indices:
            self._metrics.interceptions_by_defender[int(capturer)] += 1
        for supporters in events.capture_supporters:
            for supporter in supporters:
                self._metrics.support_events_by_defender[int(supporter)] += 1
        self._metrics.coalition_capture_count += sum(
            supporters.size >= 2 for supporters in events.coalition_supporters
        )
        active_positions = self._state.defenders.positions[
            self._state.defenders.active_mask & self._state.defenders.alive_mask
        ]
        if active_positions.shape[0] >= 2:
            deltas = active_positions[:, None, :] - active_positions[None, :, :]
            distances = np.linalg.norm(deltas, axis=-1)
            distances[np.eye(active_positions.shape[0], dtype=bool)] = np.inf
            minimum_separation: float | None = float(distances.min())
        else:
            minimum_separation = None
        self._metrics.observe_step(
            self.config.simulation.dt,
            active_defenders,
            int(np.count_nonzero(self._state.attackers.active_mask)),
            np.sum(np.linalg.norm(self._state.defenders.positions - before_position, axis=1)),
            energy_used,
            minimum_separation,
        )
        target_conflicts = count_target_conflicts(self._state)
        self._metrics.target_assignment_conflicts += target_conflicts
        self._metrics.redundant_pursuit_time += target_conflicts * self.config.simulation.dt
        self._refresh_perception()
        if self._last_graph is not None:
            self._metrics.graph_edge_density_sum += self._last_graph.metadata["edge_density"]
            self._metrics.graph_samples += 1
        update_termination(
            self._state, self.config.attackers.episode_total, self.config.simulation.max_steps
        )
        done = self._state.terminated or self._state.truncated
        observations = self._persistent_relations(
            self._observation_builder.build_all(self._state, self._last_sensing, self._adjacency)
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
                "team_interceptions_this_step": int(captured.size),
                "team_penetrations_this_step": int(penetrated.size),
                "local_interceptions_this_step": int(
                    np.count_nonzero(events.capturing_defender_indices == index)
                ),
                "supported_interceptions_this_step": int(
                    sum(np.any(supporters == index) for supporters in events.capture_supporters)
                ),
                "captured_attacker_ids": captured[
                    events.capturing_defender_indices == index
                ].tolist(),
                "deactivation_semantics": "deactivate_in_place",
                # Deprecated Stage 1 team-wide aliases:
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
        defenders, attackers = self._state.defenders, self._state.attackers
        arrays = (
            defenders.positions,
            defenders.velocities,
            defenders.headings,
            defenders.speeds,
            defenders.energy,
            attackers.positions,
            attackers.velocities,
            attackers.headings,
            attackers.speeds,
        )
        if not all(np.isfinite(array).all() for array in arrays):
            raise FloatingPointError("non-finite simulation state")
        if np.any(
            (defenders.energy < 0) | (defenders.energy > self.config.defenders.initial_energy)
        ):
            raise RuntimeError("defender energy outside legal bounds")
        if np.any(
            (defenders.speeds < self.config.defenders.min_speed)
            | (defenders.speeds > self.config.defenders.max_speed)
        ):
            raise RuntimeError("defender speed outside legal bounds")
        if defenders.active_mask.dtype != np.bool_ or defenders.alive_mask.dtype != np.bool_:
            raise RuntimeError("invalid defender mask dtype")
        assigned = defenders.assigned_target
        if np.any((assigned < -1) | (assigned >= self.config.attackers.max_count)):
            raise RuntimeError("assigned target outside legal slot range")
        if np.any(attackers.intercepted_mask & attackers.penetrated_mask):
            raise RuntimeError("attacker cannot be intercepted and penetrated")
        if np.any(attackers.active_mask & (attackers.intercepted_mask | attackers.penetrated_mask)):
            raise RuntimeError("resolved attacker cannot remain active")
        expected_time = self._state.current_step * self.config.simulation.dt
        if not np.isclose(self._state.simulation_time, expected_time):
            raise RuntimeError("simulation time inconsistent with current step")
        arena = self.config.arena
        active_defender_positions = defenders.positions[
            defenders.active_mask & defenders.alive_mask
        ]
        if active_defender_positions.size and (
            np.any(active_defender_positions[:, 0] < arena.x_min - 1e-4)
            or np.any(active_defender_positions[:, 0] > arena.x_max + 1e-4)
            or np.any(active_defender_positions[:, 1] < arena.y_min - 1e-4)
            or np.any(active_defender_positions[:, 1] > arena.y_max + 1e-4)
        ):
            raise RuntimeError("active defender outside configured numerical bounds")
        active_positions = attackers.positions[attackers.active_mask]
        if active_positions.size and (
            np.any(active_positions[:, 0] < arena.x_min - 1e-4)
            or np.any(active_positions[:, 0] > arena.x_max + 1e-4)
            or np.any(active_positions[:, 1] < arena.y_min - 1e-4)
            or np.any(active_positions[:, 1] > arena.y_max + 1e-4)
        ):
            raise RuntimeError("active attacker outside configured numerical bounds")
        if not np.isin(self._last_sensing.visibility, (False, True)).all():
            raise RuntimeError("invalid observation mask value")

    def state(self) -> NDArray[np.float32]:
        """Return the deterministic normalized centralized state."""
        return build_centralized_state(self._state, self.config)

    def active_defender_mask(self) -> NDArray[np.bool_]:
        """Return a defensive copy of the current active-defender mask."""
        return self._state.defenders.active_mask.copy()

    def fail_defender(self, index: int) -> bool:
        """Inject a deterministic defender failure for robustness evaluation."""
        if not 0 <= index < self.config.defenders.max_count:
            raise IndexError(f"defender index outside stable capacity: {index}")
        defenders = self._state.defenders
        if not defenders.alive_mask[index]:
            return False
        defenders.alive_mask[index] = False
        defenders.active_mask[index] = False
        defenders.assigned_target[index] = -1
        defenders.role[index] = int(DefenderRole.RESERVE)
        defenders.activation_timer[index] = 0
        defenders.speeds[index] = 0.0
        defenders.velocities[index] = 0.0
        if self.agents:
            self._refresh_perception()
        return True

    def activate_reserve_for_scenario(self, index: int) -> bool:
        """Activate one living reserve as an exogenous evaluation event."""
        if not 0 <= index < self.config.defenders.max_count:
            raise IndexError(f"defender index outside stable capacity: {index}")
        defenders = self._state.defenders
        if not defenders.alive_mask[index] or defenders.active_mask[index]:
            return False
        defenders.active_mask[index] = True
        defenders.role[index] = int(DefenderRole.INTERCEPTOR)
        defenders.speeds[index] = self.config.defenders.initial_speed
        defenders.velocities[index] = np.asarray(
            [
                defenders.speeds[index] * np.cos(defenders.headings[index]),
                defenders.speeds[index] * np.sin(defenders.headings[index]),
            ],
            np.float32,
        )
        self._metrics.activation_events += 1
        if self.agents:
            self._refresh_perception()
        return True

    def observe(self) -> dict[str, Any]:
        """Return current structured observations after an exogenous event."""
        return self._persistent_relations(
            self._observation_builder.build_all(self._state, self._last_sensing, self._adjacency)
        )

    def _persistent_relations(self, observations: dict[str, Any]) -> dict[str, Any]:
        """Apply the stateful random-relation persistence control to validity masks.

        Each defender keeps one uniformly drawn valid teammate and attacker until the
        incumbent becomes invalid or the dwell expires. Selection lives in the
        observation, so PPO replays exactly the masks seen during collection.
        """
        settings = self.config.observation
        if not settings.persistent_random_relations:
            return observations
        step = int(self._state.current_step)
        dwell = settings.persistent_relation_dwell_steps
        for index in range(self.config.defenders.max_count):
            observation = observations[f"defender_{index}"]
            for kind, key in enumerate(("defender_mask", "attacker_mask")):
                mask = observation[key]
                incumbent = int(self._relation_incumbent[kind, index])
                keep = (
                    incumbent >= 0
                    and bool(mask[incumbent])
                    and step - int(self._relation_selected_at[kind, index]) < dwell
                )
                if not keep:
                    valid = np.flatnonzero(mask)
                    incumbent = int(self._relation_rng.choice(valid)) if valid.size else -1
                    self._relation_incumbent[kind, index] = incumbent
                    self._relation_selected_at[kind, index] = step
                selected = np.zeros_like(mask)
                if incumbent >= 0:
                    selected[incumbent] = 1
                observation[key] = selected
        return observations

    def current_step(self) -> int:
        """Return the current episode transition count."""
        return self._state.current_step

    def trajectory_state(self) -> dict[str, Any]:
        """Return JSON-safe physical state for diagnostics and video capture."""
        return {
            "step": self._state.current_step,
            "time": self._state.simulation_time,
            "defender_positions": self._state.defenders.positions.tolist(),
            "attacker_positions": self._state.attackers.positions.tolist(),
            "attacker_active": self._state.attackers.active_mask.tolist(),
        }

    def graph(self) -> HeterogeneousGraphData:
        """Return the latest reachability-aware heterogeneous graph."""
        if self._last_graph is None:
            self._last_graph = build_graph(self._state, self.config)
        return self._last_graph

    def get_spawn_schedule(self) -> list[dict[str, int | float | str]]:
        """Return a replayable copy of the episode schedule."""
        return [event.to_dict() for event in self._schedule]

    def export_scenario(self) -> dict[str, Any]:
        """Export immutable reset data separately from evolving current state."""
        return {
            "schema_version": self.config.schema_version,
            "episode_seed": self._episode_seed,
            "rng_stream_seeds": dict(self._rng_stream_seeds),
            "initial_state": {key: value.tolist() for key, value in self._initial_snapshot.items()},
            "current_state": {
                "defender_positions": self._state.defenders.positions.tolist(),
                "defender_headings": self._state.defenders.headings.tolist(),
                "defender_speeds": self._state.defenders.speeds.tolist(),
                "defender_energy": self._state.defenders.energy.tolist(),
                "defender_active_mask": self._state.defenders.active_mask.tolist(),
                "attacker_positions": self._state.attackers.positions.tolist(),
                "attacker_active_mask": self._state.attackers.active_mask.tolist(),
                "current_step": self._state.current_step,
                "simulation_time": self._state.simulation_time,
            },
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
