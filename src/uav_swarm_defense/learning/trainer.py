"""End-to-end rollout collection and PPO optimization."""

from __future__ import annotations

import json
import platform
import random
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from tqdm.auto import tqdm

from uav_swarm_defense.algorithms.ippo import IPPO
from uav_swarm_defense.algorithms.mappo import MAPPO
from uav_swarm_defense.buffers.rollout_buffer import RolloutBuffer
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.evaluation.learned_policy import evaluate_algorithm
from uav_swarm_defense.graph_learning.checkpoint_schema import (
    graph_checkpoint_schema,
    uses_graph_schema,
    validate_graph_feature_schema,
)
from uav_swarm_defense.learning.checkpointing import (
    load_checkpoint,
    make_checkpoint,
    save_checkpoint,
)
from uav_swarm_defense.learning.compatibility import validate_checkpoint_environment
from uav_swarm_defense.learning.config import TrainingConfig
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.logging import RunLogger
from uav_swarm_defense.learning.scheduling import TrainingSchedule
from uav_swarm_defense.learning.seeding import seed_everything
from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    reject_stage4_test_partition,
    require_checkpoint_selection_partition,
    validate_seed_partitions,
)
from uav_swarm_defense.learning.transfer import (
    TransferMode,
    initialize_algorithm,
    sha256_file,
)
from uav_swarm_defense.vector_env.synchronous import SynchronousVectorEnv
from uav_swarm_defense.version import __version__


def validate_learning_environment(
    config: EnvironmentConfig, *, allow_inactive_padding: bool = False
) -> None:
    """Reject environment settings incompatible with Stage 2 motion learning."""
    if config.action.profile != "motion":
        raise ValueError("Stage 2 baselines require action.profile=motion")
    if config.action.allow_activation or config.action.allow_return_to_reserve:
        raise ValueError("Stage 2 baselines require deployment actions disabled")
    if (
        not allow_inactive_padding
        and config.defenders.initial_active_count != config.defenders.max_count
    ):
        raise ValueError("all Stage 2 learning defenders must initially be active")


def validation_mission_score(evaluation: dict[str, float], config: TrainingConfig) -> float:
    """Combine validation mission performance with explicit safety penalties."""
    return (
        evaluation["mean_interception_rate"]
        - config.checkpoint_selection.penetration_weight * evaluation["mean_penetrations"]
        - config.checkpoint_selection.collision_weight * evaluation["mean_collisions"]
    )


def constrained_selection_rank(
    evaluation: dict[str, float],
    config: TrainingConfig,
    global_step: int,
) -> tuple[float, ...]:
    """Rank validation rows by feasibility, primary metric, and safety ties."""
    selection = config.checkpoint_selection
    collision_excess = max(
        0.0,
        evaluation["mean_collision_contact_fraction"]
        - selection.maximum_collision_contact_fraction,
    )
    boundary_excess = max(
        0.0,
        evaluation["mean_boundary_contact_fraction"] - selection.maximum_boundary_contact_fraction,
    )
    feasible = collision_excess == 0.0 and boundary_excess == 0.0
    rank: list[float] = [
        float(feasible),
        (
            evaluation[selection.primary_metric]
            if feasible
            else -(collision_excess + boundary_excess)
        ),
    ]
    values = {
        "mean_unique_collision_events": evaluation["mean_unique_collision_events"],
        "mean_boundary_entry_events": evaluation["mean_boundary_entry_events"],
        "earlier_global_step": float(global_step),
    }
    rank.extend(-values[name] for name in selection.tie_breakers)
    return tuple(rank)


def build_algorithm(
    config: TrainingConfig,
    observation_dim: int,
    state_dim: int,
    ego_dim: int,
    device: torch.device,
    max_defenders: int | None = None,
    max_attackers: int | None = None,
    environment_config: EnvironmentConfig | None = None,
) -> IPPO:
    """Construct the selected parameter-shared algorithm."""
    if config.algorithm == "ippo":
        return IPPO(observation_dim, 2, config, device, environment_config)
    return MAPPO(
        observation_dim,
        2,
        state_dim,
        ego_dim,
        config,
        device,
        max_defenders,
        max_attackers,
        environment_config,
    )


class Trainer:
    """Scientifically auditable Stage 2 training orchestrator."""

    def __init__(
        self,
        learning_config: TrainingConfig,
        environment_config: EnvironmentConfig,
        run_name: str,
        resume: str | Path | None = None,
        overwrite: bool = False,
        initialize_from: str | Path | None = None,
        transfer_mode: TransferMode = "none",
        allow_oracle_diagnostic: bool = False,
        show_progress: bool = False,
    ) -> None:
        validate_learning_environment(
            environment_config,
            allow_inactive_padding=bool(learning_config.training_population_config_files),
        )
        if Path(run_name).name != run_name or run_name in {"", ".", ".."}:
            raise ValueError("run_name must be one safe path component")
        if resume is not None and overwrite:
            raise ValueError("resume and overwrite are mutually exclusive")
        if resume is not None and initialize_from is not None:
            raise ValueError("resume and transfer initialization are mutually exclusive")
        if initialize_from is None and transfer_mode != "none":
            raise ValueError("--transfer-mode requires --initialize-from")
        if initialize_from is not None and transfer_mode == "none":
            raise ValueError("--initialize-from requires an explicit transfer mode")
        if learning_config.oracle_reachability_features and not allow_oracle_diagnostic:
            raise ValueError(
                "oracle reachability is blocked from the deployment training entry point"
            )
        self.config = learning_config
        self.environment_config = environment_config
        self.run_name = run_name
        self.show_progress = show_progress
        self.run_directory = Path(learning_config.run_root) / run_name
        self._prepare_run_directory(resume, overwrite)
        if learning_config.validation_seed_file is None:
            raise ValueError("validation_seed_file is required for training")
        require_checkpoint_selection_partition(learning_config.validation_seed_file)
        self.validation_seeds = load_seed_file(
            learning_config.validation_seed_file,
            learning_config.evaluation_episodes,
        )[: learning_config.evaluation_episodes]
        # Legacy Stage 2/3 configurations declared an exposed final-test path so
        # the trainer could check disjointness. Stage 4 deliberately removes
        # that read: its sealed test files are accepted only by explicit
        # post-freeze evaluation CLIs.
        if learning_config.final_test_seed_file is not None:
            reject_stage4_test_partition(
                learning_config.final_test_seed_file,
                "trainer",
            )
            final_test_seeds = load_seed_file(learning_config.final_test_seed_file)
            validate_seed_partitions(self.validation_seeds, final_test_seeds)
        self.device = select_device(learning_config.device)
        seed_everything(
            learning_config.seed,
            learning_config.torch_deterministic,
            learning_config.cuda_benchmark,
        )
        self.training_population_configs = [
            load_config(path) for path in learning_config.training_population_config_files
        ]
        self.validation_population_configs = [
            load_config(path) for path in learning_config.validation_population_config_files
        ]
        for population in self.training_population_configs + self.validation_population_configs:
            validate_learning_environment(population, allow_inactive_padding=True)
            if (
                population.defenders.max_count != environment_config.defenders.max_count
                or population.attackers.max_count != environment_config.attackers.max_count
            ):
                raise ValueError(
                    "mixed-population configs must share the base environment capacities"
                )
        self.vector = SynchronousVectorEnv(
            environment_config,
            learning_config.num_envs,
            auto_reset=True,
            oracle_reachability_features=learning_config.oracle_reachability_features,
            population_configs=self.training_population_configs or None,
        )
        initial = self.vector.reset(
            [learning_config.seed + index * 1009 for index in range(learning_config.num_envs)]
        )
        self.observations = initial.observations
        self.states = initial.states
        self.active_masks = initial.active_masks
        self.ego_dim = self.vector.adapter.layout.ego_dim
        self.state_dim = initial.states.shape[-1]
        self.algorithm = build_algorithm(
            learning_config,
            self.vector.adapter.flat_dim,
            self.state_dim,
            self.ego_dim,
            self.device,
            environment_config.defenders.max_count,
            environment_config.attackers.max_count,
            environment_config,
        )
        self.transfer_metadata: dict[str, Any] = {
            "mode": "none",
            "parent_checkpoint": None,
            "parent_checkpoint_sha256": None,
        }
        if initialize_from is not None:
            parent_path = Path(initialize_from).resolve()
            checkpoint = load_checkpoint(parent_path, self.device)
            validate_checkpoint_environment(
                checkpoint,
                environment_config,
                self.vector.adapter,
                self.vector.envs[0].action_space(self.vector.agents[0]),
            )
            if checkpoint.get("graph_schema") is not None:
                if not uses_graph_schema(learning_config):
                    raise ValueError("graph checkpoint cannot initialize a flat target")
                validate_graph_feature_schema(
                    checkpoint["graph_schema"],
                    graph_checkpoint_schema(learning_config, environment_config),
                )
            self.transfer_metadata = {
                **initialize_algorithm(self.algorithm, checkpoint, transfer_mode),
                "parent_checkpoint": str(parent_path),
                "parent_checkpoint_sha256": sha256_file(parent_path),
                "parent_global_step": int(checkpoint["global_step"]),
                "learning_rate_schedule_restarted": (learning_config.restart_schedule_on_transfer),
                "initial_actor_learning_rate": learning_config.actor_learning_rate,
                "initial_critic_learning_rate": learning_config.critic_learning_rate,
            }
        self.logger = RunLogger(
            self.run_directory, learning_config.tensorboard, resume=resume is not None
        )
        self.global_step = 0
        self.best_evaluation_metric = float("-inf")
        self.best_mission_score = float("-inf")
        self.best_selection_rank: tuple[float, ...] | None = None
        self.schedule = TrainingSchedule.fresh(
            learning_config.evaluation_interval,
            learning_config.checkpoint_interval,
        )
        if resume is not None:
            checkpoint = load_checkpoint(resume, self.device)
            if checkpoint["algorithm"] != learning_config.algorithm:
                raise ValueError("resume checkpoint algorithm is incompatible")
            validate_checkpoint_environment(
                checkpoint,
                environment_config,
                self.vector.adapter,
                self.vector.envs[0].action_space(self.vector.agents[0]),
            )
            self.algorithm.load_state_dicts(checkpoint)
            self.global_step = int(checkpoint["global_step"])
            self.best_evaluation_metric = float(checkpoint["best_evaluation_metric"])
            best_metrics = checkpoint.get("best_evaluation_metrics") or {}
            self.best_mission_score = float(
                best_metrics.get("mission_score", self.best_evaluation_metric)
            )
            stored_rank = best_metrics.get("selection_rank")
            self.best_selection_rank = (
                tuple(float(value) for value in stored_rank)
                if isinstance(stored_rank, list)
                else None
            )
            self.transfer_metadata = checkpoint.get("transfer_metadata") or self.transfer_metadata
            self.schedule = TrainingSchedule.restore(
                checkpoint.get("training_state"),
                self.global_step,
                learning_config.evaluation_interval,
                learning_config.checkpoint_interval,
            )
            rng_states = checkpoint["rng_states"]
            random.setstate(rng_states["python"])
            np.random.set_state(rng_states["numpy"])
            torch.set_rng_state(rng_states["torch"].cpu())
            if torch.cuda.is_available() and rng_states["cuda"]:
                torch.cuda.set_rng_state_all([state.cpu() for state in rng_states["cuda"]])
        self._write_run_files()

    def _prepare_run_directory(self, resume: str | Path | None, overwrite: bool) -> None:
        """Refuse accidental run mixing; overwrite only on explicit request."""
        exists_with_content = self.run_directory.exists() and any(self.run_directory.iterdir())
        if exists_with_content and resume is None and not overwrite:
            raise FileExistsError(
                f"run directory already contains artifacts: {self.run_directory}; "
                "choose a new run name or pass --overwrite"
            )
        if self.run_directory.exists() and overwrite:
            shutil.rmtree(self.run_directory)

    def _write_run_files(self) -> None:
        self.run_directory.mkdir(parents=True, exist_ok=True)
        (self.run_directory / "resolved_learning_config.yaml").write_text(
            yaml.safe_dump(self.config.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        (self.run_directory / "resolved_environment_config.yaml").write_text(
            yaml.safe_dump(self.environment_config.model_dump(mode="json"), sort_keys=True),
            encoding="utf-8",
        )
        if self.training_population_configs:
            population_directory = self.run_directory / "resolved_population_configs"
            population_directory.mkdir(exist_ok=True)
            for role, populations in (
                ("training", self.training_population_configs),
                ("validation", self.validation_population_configs),
            ):
                for index, population in enumerate(populations):
                    label = (
                        f"{role}_{index}_"
                        f"{population.defenders.initial_active_count}d"
                        f"{population.attackers.episode_total}a.yaml"
                    )
                    (population_directory / label).write_text(
                        yaml.safe_dump(population.model_dump(mode="json"), sort_keys=True),
                        encoding="utf-8",
                    )
        layout = self.vector.adapter.layout.to_dict()
        (self.run_directory / "observation_layout.json").write_text(
            json.dumps(layout, indent=2), encoding="utf-8"
        )
        self.logger.save_manifest(
            {
                "schema_version": ("3.0" if uses_graph_schema(self.config) else "2.2"),
                "package_version": __version__,
                "algorithm": self.config.algorithm,
                "seed": self.config.seed,
                "experiment_protocol": self.config.experiment_protocol,
                "device": str(self.device),
                "torch_version": torch.__version__,
                "cuda_version": torch.version.cuda,
                "python_version": platform.python_version(),
                "platform": platform.platform(),
                "gpu": (
                    torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None
                ),
                "observation_dim": self.vector.adapter.flat_dim,
                "state_dim": self.state_dim,
                "ego_dim": self.ego_dim,
                "validation_seed_file": self.config.validation_seed_file,
                "final_test_seed_file": self.config.final_test_seed_file,
                "validation_seeds": self.validation_seeds,
                "training_population_config_files": (self.config.training_population_config_files),
                "validation_population_config_files": (
                    self.config.validation_population_config_files
                ),
                "population_sampling": (
                    "deterministic_balanced_rotation"
                    if self.training_population_configs
                    else "fixed_population"
                ),
                "critic_variant": self.config.critic_variant,
                "actor_encoder": self.config.actor_encoder,
                "critic_encoder": self.config.critic_encoder,
                "graph_schema": graph_checkpoint_schema(self.config, self.environment_config)
                if uses_graph_schema(self.config)
                else None,
                "critic_parameter_count": sum(
                    parameter.numel() for parameter in self.algorithm.critic.parameters()
                ),
                "actor_parameter_count": sum(
                    parameter.numel() for parameter in self.algorithm.actor.parameters()
                ),
                "transfer": self.transfer_metadata,
                "git_commit": self._git_commit(),
                "deployment_allowed": not self.config.oracle_reachability_features,
                "diagnostic_information_source": (
                    "ground_truth_simulator_state"
                    if self.config.oracle_reachability_features
                    else "decentralized_local_track"
                ),
            }
        )

    @staticmethod
    def _git_commit() -> str | None:
        """Return repository provenance when training inside a Git checkout."""
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            check=False,
            capture_output=True,
            text=True,
        )
        return result.stdout.strip() if result.returncode == 0 else None

    def _checkpoint(self, name: str) -> Path:
        checkpoint = make_checkpoint(
            self.algorithm,
            self.global_step,
            self.config,
            self.environment_config,
            self.vector.adapter.layout.to_dict(),
            self.best_evaluation_metric,
            self.schedule.to_dict(),
            {
                "interception_rate": self.best_evaluation_metric,
                "mission_score": self.best_mission_score,
                "selection_rank": list(self.best_selection_rank)
                if self.best_selection_rank is not None
                else None,
            },
            self.transfer_metadata,
        )
        path = self.run_directory / "checkpoints" / name
        save_checkpoint(path, checkpoint)
        return path

    def _evaluate_validation(self) -> dict[str, float]:
        """Evaluate each validation population with equal population weight."""
        populations = self.validation_population_configs or [self.environment_config]
        summaries: list[dict[str, float]] = []
        for population_index, population in enumerate(populations, start=1):
            population_label = (
                f"{population.defenders.initial_active_count}d/"
                f"{population.attackers.episode_total}a"
            )
            if self.show_progress:
                tqdm.write(
                    f"[{self.run_name}] validation population "
                    f"{population_index}/{len(populations)} ({population_label}), "
                    f"episodes={len(self.validation_seeds)}"
                )
            summary = evaluate_algorithm(
                self.algorithm,
                population,
                self.validation_seeds,
                self.device,
                oracle_reachability_features=self.config.oracle_reachability_features,
            )
            summaries.append(summary)
            if self.show_progress:
                tqdm.write(
                    f"[{self.run_name}] validation complete ({population_label}): "
                    f"interception={summary['mean_interception_rate']:.3f}"
                )
        shared_numeric = set.intersection(
            *(
                {key for key, value in summary.items() if isinstance(value, int | float)}
                for summary in summaries
            )
        )
        result = {
            key: float(np.mean([summary[key] for summary in summaries]))
            for key in sorted(shared_numeric)
        }
        for population, summary in zip(populations, summaries, strict=True):
            label = (
                f"population_{population.defenders.initial_active_count}d"
                f"{population.attackers.episode_total}a"
            )
            for metric in (
                "mean_interception_rate",
                "mean_penetrations",
                "perfect_defense_rate",
                "mean_collision_contact_fraction",
                "mean_boundary_contact_fraction",
            ):
                result[f"{label}_{metric}"] = float(summary[metric])
        result["population_count"] = float(len(populations))
        return result

    def _collect(self, rollout_steps: int) -> tuple[RolloutBuffer, list[dict[str, Any]], float]:
        buffer = RolloutBuffer(
            rollout_steps,
            self.config.num_envs,
            self.vector.num_agents,
            self.vector.adapter.flat_dim,
            self.ego_dim,
            self.state_dim,
            2,
        )
        completed: list[dict[str, Any]] = []
        start = time.perf_counter()
        for _ in range(rollout_steps):
            observations = torch.from_numpy(self.observations)
            states = torch.from_numpy(self.states)
            active = torch.from_numpy(self.active_masks)
            ego = observations[..., : self.ego_dim]
            actions, log_probs, pre_tanh, values = self.algorithm.act(
                observations, states, ego, active
            )
            transition = self.vector.step(actions.cpu().numpy())
            with torch.no_grad():
                final_observations = torch.from_numpy(transition.final_observations)
                final_states = torch.from_numpy(transition.final_states)
                truncation_values = self.algorithm.values(
                    final_observations.to(self.device),
                    final_states.to(self.device),
                    final_observations[..., : self.ego_dim].to(self.device),
                ).cpu()
            buffer.add(
                observations,
                ego,
                states,
                actions.cpu(),
                pre_tanh.cpu(),
                log_probs.cpu(),
                values.cpu(),
                torch.from_numpy(transition.rewards),
                torch.from_numpy(transition.terminated),
                torch.from_numpy(transition.truncated),
                active,
                truncation_values,
            )
            completed.extend(metric for metric in transition.episode_metrics if metric is not None)
            self.observations = transition.observations
            self.states = transition.states
            self.active_masks = transition.active_masks
            self.global_step += self.config.num_envs
        with torch.no_grad():
            observations = torch.from_numpy(self.observations).to(self.device)
            final_values = self.algorithm.values(
                observations,
                torch.from_numpy(self.states).to(self.device),
                observations[..., : self.ego_dim],
            ).cpu()
        buffer.finish(
            final_values,
            self.config.gamma,
            self.config.gae_lambda,
            self.config.normalize_advantages,
        )
        return buffer, completed, time.perf_counter() - start

    def _training_metrics(
        self,
        buffer: RolloutBuffer,
        completed: list[dict[str, Any]],
        duration: float,
        update_metrics: dict[str, float],
    ) -> dict[str, Any]:
        interception_rates = [item["interception_rate"] for item in completed]
        penetrations = [item["penetrations"] for item in completed]
        actions = buffer.actions[buffer.active_masks.bool()]
        result = {
            **update_metrics,
            "rollout_return": float(buffer.rewards.sum(0).mean()),
            "interception_rate": float(np.mean(interception_rates)) if interception_rates else 0.0,
            "penetrations": float(np.mean(penetrations)) if penetrations else 0.0,
            "completed_episodes": float(len(completed)),
            "throughput_env_steps_per_second": (
                buffer.shape[0] * self.config.num_envs / max(duration, 1e-9)
            ),
            "mean_action": float(actions.mean()) if actions.numel() else 0.0,
            "action_saturation_fraction": float((actions.abs() > 0.98).float().mean())
            if actions.numel()
            else 0.0,
            "gpu_memory_bytes": float(
                torch.cuda.max_memory_allocated(self.device) if self.device.type == "cuda" else 0
            ),
            "advantage_mean": float(buffer.advantages[buffer.active_masks.bool()].mean()),
            "advantage_variance": float(
                buffer.advantages[buffer.active_masks.bool()].var(unbiased=False)
            ),
            "actor_learning_rate": float(self.algorithm.actor_optimizer.param_groups[0]["lr"]),
            "critic_learning_rate": float(self.algorithm.critic_optimizer.param_groups[0]["lr"]),
            "schedule_phase": (
                "transfer_finetune" if self.transfer_metadata["mode"] != "none" else "base_training"
            ),
        }
        if self.config.extended_diagnostics:
            active = buffer.active_masks.bool()
            result.update(
                {
                    "advantage_standard_deviation": float(
                        buffer.advantages[active].std(unbiased=False)
                    ),
                    "return_mean": float(buffer.returns[active].mean()),
                    "return_standard_deviation": float(
                        buffer.returns[active].std(unbiased=False)
                    ),
                }
            )
        return result

    def train(self) -> dict[str, Any]:
        """Run until the configured global environment-step budget."""
        last_evaluation = -1
        training_start = time.perf_counter()
        progress = tqdm(
            total=self.config.total_environment_steps,
            initial=self.global_step,
            desc=self.run_name,
            unit="step",
            dynamic_ncols=True,
            disable=not self.show_progress,
        )
        try:
            while self.global_step < self.config.total_environment_steps:
                previous_step = self.global_step
                if self.config.anneal_learning_rate:
                    fraction = max(
                        0.0, 1.0 - self.global_step / self.config.total_environment_steps
                    )
                    self.algorithm.actor_optimizer.param_groups[0]["lr"] = max(
                        self.config.minimum_learning_rate,
                        fraction * self.config.actor_learning_rate,
                    )
                    self.algorithm.critic_optimizer.param_groups[0]["lr"] = max(
                        self.config.minimum_learning_rate,
                        fraction * self.config.critic_learning_rate,
                    )
                remaining = self.config.total_environment_steps - self.global_step
                rollout_steps = min(
                    self.config.rollout_steps,
                    max(1, (remaining + self.config.num_envs - 1) // self.config.num_envs),
                )
                buffer, completed, duration = self._collect(rollout_steps)
                update_start = time.perf_counter()
                update_metrics = self.algorithm.update(buffer, self.schedule.update_index)
                update_duration = time.perf_counter() - update_start
                update_metrics["ppo_update_duration_seconds"] = update_duration
                update_metrics["ppo_updates_per_second"] = 1.0 / max(update_duration, 1e-9)
                self.schedule.update_index += 1
                training_metrics = self._training_metrics(
                    buffer,
                    completed,
                    duration,
                    update_metrics,
                )
                self.logger.log_training(self.global_step, training_metrics)
                if self.config.extended_diagnostics:
                    diagnostic_names = {
                        "policy_loss",
                        "value_loss",
                        "total_loss",
                        "approx_kl",
                        "clip_fraction",
                        "entropy",
                        "mean_log_std",
                        "mean_action_std",
                        "learning_rate",
                        "advantage_mean",
                        "advantage_standard_deviation",
                        "return_mean",
                        "return_standard_deviation",
                        "actor_gradient_norm",
                        "critic_gradient_norm",
                        "actor_gradient_norm_std",
                        "critic_gradient_norm_std",
                        "actor_gradient_clip_fraction",
                        "critic_gradient_clip_fraction",
                        "explained_variance",
                    }
                    self.logger.log_diagnostics(
                        self.global_step,
                        {
                            "update": self.schedule.update_index,
                            "seed": self.config.seed,
                            "relation_budget": self.config.relation_budget_label or "unspecified",
                            **{
                                key: value
                                for key, value in training_metrics.items()
                                if key in diagnostic_names
                            },
                        },
                    )
                progress.update(self.global_step - previous_step)
                progress.set_postfix(
                    interception=f"{training_metrics['interception_rate']:.3f}",
                    rollout_return=f"{training_metrics['rollout_return']:.2f}",
                    fps=f"{training_metrics['throughput_env_steps_per_second']:.0f}",
                    refresh=False,
                )
                checkpoint_due = self.schedule.checkpoint_due(
                    self.global_step, self.config.checkpoint_interval
                )
                if checkpoint_due:
                    self._checkpoint(f"step_{self.global_step}.pt")
                periodic_evaluation_due = self.schedule.evaluation_due(
                    self.global_step, self.config.evaluation_interval
                )
                evaluate_now = periodic_evaluation_due or (
                    self.global_step >= self.config.total_environment_steps
                    and self.global_step != last_evaluation
                )
                if evaluate_now and self.global_step != last_evaluation:
                    evaluation = self._evaluate_validation()
                    mission_score = validation_mission_score(evaluation, self.config)
                    evaluation["mission_score"] = mission_score
                    selection_rank = constrained_selection_rank(
                        evaluation, self.config, self.global_step
                    )
                    evaluation["selection_feasible"] = selection_rank[0]
                    self.logger.log_evaluation(self.global_step, evaluation)
                    if self.show_progress:
                        progress.write(
                            f"[{self.run_name}] validation step={self.global_step} "
                            f"interception={evaluation['mean_interception_rate']:.3f} "
                            f"mission={mission_score:.3f}"
                        )
                    metric = evaluation["mean_interception_rate"]
                    interception_improved = metric >= self.best_evaluation_metric
                    mission_improved = mission_score >= self.best_mission_score
                    if self.config.checkpoint_selection.mode == "constrained":
                        selected_improved = (
                            self.best_selection_rank is None
                            or selection_rank > self.best_selection_rank
                        )
                    else:
                        selected_improved = mission_improved
                    if interception_improved:
                        self.best_evaluation_metric = metric
                    if mission_improved:
                        self.best_mission_score = mission_score
                    if selected_improved:
                        self.best_selection_rank = selection_rank
                    if interception_improved:
                        self._checkpoint("best_interception.pt")
                        self._checkpoint("best.pt")
                    if selected_improved:
                        self._checkpoint("best_mission.pt")
                        if self.config.checkpoint_selection.mode == "constrained":
                            self._checkpoint("best_constrained.pt")
                    last_evaluation = self.global_step
                self._checkpoint("latest.pt")
        except (KeyboardInterrupt, FloatingPointError):
            self._checkpoint("interrupt.pt")
            raise
        finally:
            progress.close()
            self.vector.close()
            self.logger.close()
        summary = {
            "requested_environment_steps": self.config.total_environment_steps,
            "global_step": self.global_step,
            "best_evaluation_interception_rate": self.best_evaluation_metric,
            "best_validation_mission_score": self.best_mission_score,
            "run_directory": str(self.run_directory),
            "ppo_updates": self.schedule.update_index,
            "wall_clock_seconds": time.perf_counter() - training_start,
            "transfer": self.transfer_metadata,
        }
        (self.run_directory / "reports" / "run_summary.md").write_text(
            "# Run summary\n\n"
            f"- Algorithm: {self.config.algorithm}\n"
            f"- Requested environment steps: {self.config.total_environment_steps}\n"
            f"- Completed environment steps: {self.global_step}\n"
            f"- PPO updates: {self.schedule.update_index}\n"
            f"- Best mean interception rate: {self.best_evaluation_metric:.6f}\n"
            f"- Best mission score: {self.best_mission_score:.6f}\n"
            f"- Transfer mode: {self.transfer_metadata['mode']}\n"
            f"- Wall-clock seconds: {summary['wall_clock_seconds']:.3f}\n",
            encoding="utf-8",
        )
        return summary
