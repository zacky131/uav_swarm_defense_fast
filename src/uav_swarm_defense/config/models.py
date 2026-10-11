"""Strict Pydantic models for physical and experimental parameters."""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class StrictModel(BaseModel):
    """Base model that rejects misspelled configuration keys."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class ArenaConfig(StrictModel):
    """Planar arena and protected-line geometry."""

    x_min: float = -5.0
    x_max: float = 100.0
    y_min: float = -40.0
    y_max: float = 40.0
    defense_line_x: float = 0.0


class SimulationConfig(StrictModel):
    """Numerical integration and episode settings."""

    dt: float = Field(0.2, gt=0)
    max_steps: int = Field(600, gt=0)
    strict_debug: bool = False


class DefenderConfig(StrictModel):
    """Defender population, motion, capture, and energy settings."""

    max_count: int = Field(8, gt=0)
    initial_active_count: int = Field(4, ge=0)
    min_speed: float = Field(0.0, ge=0)
    max_speed: float = Field(8.0, gt=0)
    initial_speed: float = Field(3.0, ge=0)
    max_acceleration: float = Field(2.0, gt=0)
    max_turn_rate: float = Field(1.2, gt=0)
    capture_radius: float = Field(1.5, gt=0)
    capture_support_radius: float = Field(2.5, gt=0)
    collision_radius: float = Field(0.75, gt=0)
    initial_energy: float = Field(1.0, gt=0)
    idle_energy_rate: float = Field(0.00005, ge=0)
    motion_energy_rate: float = Field(0.0002, ge=0)
    acceleration_energy_rate: float = Field(0.0001, ge=0)
    activation_delay_steps: int = Field(0, ge=0)
    activation_energy_cost: float = Field(0.0, ge=0)
    reserve_x: float = -2.5


class AttackerConfig(StrictModel):
    """Attacker population and constrained-motion settings."""

    max_count: int = Field(40, gt=0)
    episode_total: int = Field(20, gt=0)
    min_speed: float = Field(4.0, gt=0)
    max_speed: float = Field(5.5, gt=0)
    max_turn_rate: float = Field(0.8, gt=0)
    strategy: str = "direct"
    target_mode: Literal["nearest", "random", "group_shared"] = "nearest"
    reactive_repulsion: float = Field(2.0, ge=0)
    reactive_range: float = Field(15.0, gt=0)
    candidate_points: int = Field(21, ge=3)
    group_offsets: list[float] = Field(default_factory=lambda: [-20.0, 0.0, 20.0])


class WaveConfig(StrictModel):
    """One wave in a multi-wave spawn schedule."""

    start_time: float = Field(0.0, ge=0)
    count: int = Field(..., gt=0)
    duration: float = Field(0.0, ge=0)
    strategy: str = "direct"
    group_count: int = Field(1, gt=0)


class FixedSpawnConfig(StrictModel):
    """One deterministic fixed spawn entry."""

    time: float = Field(..., ge=0)
    y: float | None = None
    strategy: str = "direct"
    group_id: int = Field(0, ge=0)


class SpawnConfig(StrictModel):
    """Reproducible spawn scheduler settings."""

    mode: Literal["fixed_schedule", "uniform", "poisson", "multi_wave"] = "uniform"
    spawn_x_min: float = 70.0
    spawn_x_max: float = 95.0
    y_min: float = -35.0
    y_max: float = 35.0
    start_time: float = Field(1.0, ge=0)
    end_time: float = Field(60.0, gt=0)
    poisson_rate: float = Field(0.5, gt=0)
    minimum_separation: float = Field(0.5, ge=0)
    fixed: list[FixedSpawnConfig] = Field(default_factory=list)
    waves: list[WaveConfig] = Field(default_factory=list)


class SensorConfig(StrictModel):
    """Local sensing and observation-noise settings."""

    range: float = Field(30.0, gt=0)
    field_of_view: float = Field(6.283185307179586, gt=0, le=6.283185307179586)
    position_noise_std: float = Field(0.0, ge=0)
    velocity_noise_std: float = Field(0.0, ge=0)
    missed_detection_probability: float = Field(0.0, ge=0, le=1)
    false_positive_count: int = Field(0, ge=0)
    max_track_age: int = Field(5, ge=0)
    observation_delay_steps: int = Field(0, ge=0)


class CommunicationConfig(StrictModel):
    """Environment-configured communication topology and channel."""

    mode: Literal[
        "none", "range_limited", "fully_connected", "top_k_nearest", "top_k_relevance"
    ] = "range_limited"
    range: float = Field(40.0, gt=0)
    top_k: int = Field(3, ge=0)
    delay_steps: int = Field(0, ge=0)
    packet_loss_probability: float = Field(0.0, ge=0, le=1)
    max_messages_per_defender: int = Field(8, ge=0)


class RewardConfig(StrictModel):
    """Team and local reward weights."""

    intercept: float = 1.0
    penetration: float = 1.0
    time: float = 0.001
    active_defender: float = 0.0005
    energy: float = 0.01
    collision: float = 0.1
    boundary: float = 0.05
    invalid_action: float = 0.01
    progress: float = 0.0
    team_share: float = Field(1.0, ge=0, le=1)


class ObservationConfig(StrictModel):
    """Structured local observation settings."""

    attacker_sort: Literal["slot", "distance", "penetration_urgency", "reachability_urgency"] = (
        "slot"
    )
    include_ego_in_defenders: bool = False
    reserve_base_summary: bool = True
    strict_local_actor: bool = False
    # Persistence control: keep one uniformly drawn valid teammate and attacker per
    # defender until it becomes invalid or the dwell expires; all others are masked.
    persistent_random_relations: bool = False
    persistent_relation_dwell_steps: int = Field(13, gt=0)


class ActionConfig(StrictModel):
    """Action profile and deployment behavior."""

    profile: Literal["motion", "hybrid", "hierarchical"] = "motion"
    allow_activation: bool = True
    allow_return_to_reserve: bool = True

    @model_validator(mode="after")
    def warn_deactivate_in_place(self) -> ActionConfig:
        """Warn that deployment command 2 is not a physical return-to-base maneuver."""
        if self.profile in {"hybrid", "hierarchical"} and self.allow_return_to_reserve:
            warnings.warn(
                "hybrid deployment command 2 performs deactivate_in_place; "
                "it does not physically return the defender to base",
                UserWarning,
                stacklevel=2,
            )
        return self


class GraphConfig(StrictModel):
    """Reachability graph and deterministic pruning settings."""

    pruning: Literal[
        "complete", "range", "top_k_distance", "top_k_reachability", "top_k_relevance"
    ] = "top_k_relevance"
    top_k: int = Field(5, gt=0)
    range: float = Field(50.0, gt=0)
    max_time: float = Field(120.0, gt=0)
    turn_delay_weight: float = Field(0.5, ge=0)


class RenderingConfig(StrictModel):
    """Optional renderer settings."""

    width: int = Field(800, gt=0)
    height: int = Field(600, gt=0)
    fps: int = Field(5, gt=0)
    show_sensing: bool = False
    show_assignments: bool = True
    show_trajectories: bool = False


class ScenarioConfig(StrictModel):
    """Scenario identity and default random seed."""

    name: str = "default"
    seed: int = 0


class EnvironmentConfig(StrictModel):
    """Complete resolved configuration for one environment instance."""

    schema_version: str = "1.0"
    arena: ArenaConfig = Field(default_factory=ArenaConfig)
    simulation: SimulationConfig = Field(default_factory=SimulationConfig)
    defenders: DefenderConfig = Field(default_factory=DefenderConfig)
    attackers: AttackerConfig = Field(default_factory=AttackerConfig)
    spawn: SpawnConfig = Field(default_factory=SpawnConfig)
    sensor: SensorConfig = Field(default_factory=SensorConfig)
    communication: CommunicationConfig = Field(default_factory=CommunicationConfig)
    reward: RewardConfig = Field(default_factory=RewardConfig)
    observation: ObservationConfig = Field(default_factory=ObservationConfig)
    action: ActionConfig = Field(default_factory=ActionConfig)
    graph: GraphConfig = Field(default_factory=GraphConfig)
    rendering: RenderingConfig = Field(default_factory=RenderingConfig)
    scenario: ScenarioConfig = Field(default_factory=ScenarioConfig)

    @model_validator(mode="after")
    def validate_cross_fields(self) -> EnvironmentConfig:
        """Validate constraints involving multiple configuration sections."""
        a, d, t = self.arena, self.defenders, self.attackers
        if not (a.x_min < a.defense_line_x < a.x_max and a.y_min < a.y_max):
            raise ValueError("arena bounds must contain the defense line and have valid ranges")
        if not (d.min_speed <= d.initial_speed <= d.max_speed):
            raise ValueError("defender min_speed <= initial_speed <= max_speed is required")
        if d.initial_active_count > d.max_count:
            raise ValueError("initial active defenders cannot exceed maximum defenders")
        if t.min_speed > t.max_speed:
            raise ValueError("attacker min_speed cannot exceed max_speed")
        if t.episode_total > t.max_count:
            raise ValueError("episode attacker total cannot exceed maximum attacker slots")
        if self.sensor.range < d.capture_radius:
            raise ValueError("sensor range must be at least the capture radius")
        if d.capture_support_radius < d.capture_radius:
            raise ValueError("capture support radius must be at least the capture radius")
        if self.communication.top_k > max(0, d.max_count - 1):
            raise ValueError("communication top_k cannot exceed max defenders - 1")
        if self.spawn.spawn_x_min > self.spawn.spawn_x_max:
            raise ValueError("spawn x range is invalid")
        if self.spawn.y_min < a.y_min or self.spawn.y_max > a.y_max:
            raise ValueError("spawn y range must lie inside arena")
        if self.spawn.mode == "fixed_schedule" and len(self.spawn.fixed) != t.episode_total:
            raise ValueError("fixed schedule length must equal episode_total")
        if (
            self.spawn.mode == "multi_wave"
            and sum(w.count for w in self.spawn.waves) != t.episode_total
        ):
            raise ValueError("wave counts must sum to episode_total")
        return self

    def save_resolved(self, path: str | Path) -> None:
        """Serialize the fully resolved configuration as stable JSON."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.model_dump(mode="json"), indent=2, sort_keys=True) + "\n")
