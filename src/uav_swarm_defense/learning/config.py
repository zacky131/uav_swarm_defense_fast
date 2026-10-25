"""Strict configuration models for IPPO and MAPPO experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class LearningModel(BaseModel):
    """Base model rejecting misspelled learning options."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)


SelectionTieBreaker = Literal[
    "mean_unique_collision_events",
    "mean_boundary_entry_events",
    "earlier_global_step",
]


def default_selection_tie_breakers() -> list[SelectionTieBreaker]:
    """Return deterministic constrained-selection tie breakers."""
    return [
        "mean_unique_collision_events",
        "mean_boundary_entry_events",
        "earlier_global_step",
    ]


class AlgorithmConfig(LearningModel):
    """Algorithm selection."""

    algorithm: Literal["ippo", "mappo"] = "mappo"


class NetworkConfig(LearningModel):
    """Shared actor and critic architecture."""

    hidden_sizes: list[int] = Field(default_factory=lambda: [256, 256], min_length=1)
    activation: Literal["tanh", "relu"] = "tanh"
    orthogonal_initialization: bool = True
    actor_output_gain: float = Field(0.01, gt=0)
    critic_output_gain: float = Field(1.0, gt=0)
    log_std_min: float = -5.0
    log_std_max: float = 2.0
    critic_variant: Literal[
        "agent_conditioned",
        "team_value",
        "normalized_agent_conditioned",
        "entity_pooled",
    ] = "agent_conditioned"
    critic_normalization_clip: float = Field(10.0, gt=0)
    actor_encoder: Literal[
        "flat",
        "deepsets",
        "filtered_mlp_k1",
        "relation_prior_matched",
        "relation_prior_urgency",
        "relation_prior_intercept",
        "relation_prior_doctrine",
        "relation_full",
        "relation_distance",
        "relation_distance_random",
        "relation_distance_sticky_random",
        "relation_distance_shared",
        "relation_distance_geometry_only",
        "attention",
        "relation_reachability",
        "relation_reachability_topk",
        "relation_distance_reachability",
        "magat_relation_attention",
        "casec_sparse_relation",
    ] = "flat"
    critic_encoder: (
        Literal[
            "local_flat",
            "m1_agent_conditioned",
            "m2_team_value",
            "graph_team_value",
        ]
        | None
    ) = None
    graph_embedding_dim: int = Field(64, gt=0)
    graph_edge_embedding_dim: int = Field(32, gt=0)
    graph_message_layers: int = Field(2, gt=0)
    graph_attention_heads: int = Field(4, gt=0)
    graph_top_k: int = Field(2, gt=0)
    random_relation_dwell_steps: int = Field(13, gt=0)
    random_relation_mode: Literal["step", "dwell", "episode_fixed"] = "step"
    casec_auxiliary_coefficient: float = Field(0.0, ge=0)
    graph_aggregation: Literal["masked_mean", "masked_sum", "masked_max", "masked_attention"] = "masked_mean"
    actor_head_hidden_sizes: list[int] = Field(default_factory=lambda: [128], min_length=1)
    reachability_variant: Literal[
        "observed",
        "oracle",
        "t_pen",
        "t_int",
        "rho",
        "t_pen_t_int",
        "confidence_age",
        "reliability_gated",
    ] = "observed"
    oracle_reachability_features: bool = False


class RolloutConfig(LearningModel):
    """Rollout collection settings."""

    num_envs: int = Field(8, gt=0)
    rollout_steps: int = Field(256, gt=0)
    num_minibatches: int = Field(8, gt=0)


class PPOConfig(LearningModel):
    """PPO and GAE coefficients."""

    update_epochs: int = Field(5, gt=0)
    gamma: float = Field(0.99, ge=0, le=1)
    gae_lambda: float = Field(0.95, ge=0, le=1)
    clip_coefficient: float = Field(0.2, gt=0, lt=1)
    value_clip_coefficient: float = Field(0.2, gt=0)
    entropy_coefficient: float = Field(0.01, ge=0)
    value_loss_coefficient: float = Field(0.5, ge=0)
    max_gradient_norm: float = Field(0.5, gt=0)
    target_kl: float | None = Field(None, gt=0)
    normalize_advantages: bool = True


class OptimizerConfig(LearningModel):
    """Separate actor and critic optimizer settings."""

    actor_learning_rate: float = Field(3e-4, gt=0)
    critic_learning_rate: float = Field(3e-4, gt=0)
    minimum_learning_rate: float = Field(0.0, ge=0)
    adam_epsilon: float = Field(1e-5, gt=0)
    anneal_learning_rate: bool = True
    restart_schedule_on_transfer: bool = True


class CheckpointSelectionConfig(LearningModel):
    """Collision-aware validation checkpoint selection."""

    mode: Literal["legacy_score", "constrained"] = "legacy_score"
    metric: Literal["mission_score"] = "mission_score"
    primary_metric: Literal["mean_interception_rate"] = "mean_interception_rate"
    penetration_weight: float = Field(0.05, ge=0)
    collision_weight: float = Field(0.02, ge=0)
    maximum_collision_contact_fraction: float = Field(0.02, ge=0, le=1)
    maximum_boundary_contact_fraction: float = Field(0.05, ge=0, le=1)
    tie_breakers: list[SelectionTieBreaker] = Field(default_factory=default_selection_tie_breakers)


class EvaluationConfig(LearningModel):
    """Periodic deterministic evaluation settings."""

    evaluation_interval: int = Field(10_000, gt=0)
    evaluation_episodes: int = Field(20, gt=0)
    validation_seed_file: str | None = None
    final_test_seed_file: str | None = None


class LoggingConfig(LearningModel):
    """Run artifact settings."""

    run_root: str = "runs"
    tensorboard: bool = True
    extended_diagnostics: bool = False
    relation_budget_label: str | None = None


class CheckpointConfig(LearningModel):
    """Checkpoint cadence."""

    checkpoint_interval: int = Field(25_000, gt=0)


class DeviceConfig(LearningModel):
    """Torch execution policy."""

    device: str = "auto"
    torch_deterministic: bool = False
    cuda_benchmark: bool = False


class TrainingConfig(
    AlgorithmConfig,
    NetworkConfig,
    RolloutConfig,
    PPOConfig,
    OptimizerConfig,
    EvaluationConfig,
    LoggingConfig,
    CheckpointConfig,
    DeviceConfig,
):
    """Fully resolved flat experiment configuration."""

    seed: int = 42
    total_environment_steps: int = Field(50_000, gt=0)
    normalize_observations: bool = False
    normalize_returns: bool = False
    experiment_protocol: str | None = None
    training_population_config_files: list[str] = Field(default_factory=list)
    validation_population_config_files: list[str] = Field(default_factory=list)
    checkpoint_selection: CheckpointSelectionConfig = Field(
        default_factory=CheckpointSelectionConfig
    )

    @model_validator(mode="after")
    def validate_batching(self) -> TrainingConfig:
        """Ensure deterministic equal-size environment-time minibatches."""
        batch = self.num_envs * self.rollout_steps
        if batch % self.num_minibatches:
            raise ValueError("num_envs * rollout_steps must be divisible by num_minibatches")
        if self.log_std_min >= self.log_std_max:
            raise ValueError("log_std_min must be smaller than log_std_max")
        if self.minimum_learning_rate > min(self.actor_learning_rate, self.critic_learning_rate):
            raise ValueError("minimum_learning_rate cannot exceed either initial learning rate")
        if self.graph_embedding_dim % self.graph_attention_heads:
            raise ValueError("graph_embedding_dim must be divisible by graph_attention_heads")
        if self.actor_encoder == "casec_sparse_relation":
            if self.casec_auxiliary_coefficient <= 0:
                raise ValueError("CASEC sparse relation requires a positive auxiliary coefficient")
        elif self.casec_auxiliary_coefficient != 0:
            raise ValueError("CASEC auxiliary loss is valid only for the CASEC actor")
        if self.oracle_reachability_features != (self.reachability_variant == "oracle"):
            raise ValueError(
                "oracle_reachability_features must be true exactly for the oracle variant"
            )
        sticky = self.actor_encoder == "relation_distance_sticky_random"
        if sticky != (self.random_relation_mode in {"dwell", "episode_fixed"}):
            raise ValueError(
                "sticky-random actor requires random_relation_mode=dwell or episode_fixed; "
                "other actors require random_relation_mode=step"
            )
        if bool(self.training_population_config_files) != bool(
            self.validation_population_config_files
        ):
            raise ValueError(
                "mixed-population training requires both training and validation "
                "population config files"
            )
        if len(set(self.training_population_config_files)) != len(
            self.training_population_config_files
        ):
            raise ValueError("training population config files must be unique")
        if len(set(self.validation_population_config_files)) != len(
            self.validation_population_config_files
        ):
            raise ValueError("validation population config files must be unique")
        return self


def load_training_config(path: str | Path) -> TrainingConfig:
    """Load and strictly validate a learning YAML file."""
    with Path(path).open(encoding="utf-8") as stream:
        data = yaml.safe_load(stream) or {}
    if not isinstance(data, dict):
        raise ValueError("learning configuration root must be a mapping")
    return TrainingConfig.model_validate(data)
