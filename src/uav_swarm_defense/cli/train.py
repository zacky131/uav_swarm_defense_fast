"""Command-line entry point for Stage 2 PPO training."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.trainer import Trainer


def build_parser() -> argparse.ArgumentParser:
    """Build the training argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-config", required=True)
    parser.add_argument("--env-config", required=True)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--total-steps", type=int)
    parser.add_argument("--device")
    parser.add_argument("--num-envs", type=int)
    parser.add_argument(
        "--tensorboard",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="override TensorBoard event logging from the learning configuration",
    )
    parser.add_argument(
        "--progress",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="show live PPO and validation progress (use conda run --no-capture-output)",
    )
    parser.add_argument(
        "--plot-training",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="write PNG/PDF training dashboards after a successful run",
    )
    parser.add_argument(
        "--actor-encoder",
        choices=(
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
        ),
    )
    parser.add_argument(
        "--critic-encoder",
        choices=(
            "local_flat",
            "m1_agent_conditioned",
            "m2_team_value",
            "graph_team_value",
        ),
    )
    parser.add_argument(
        "--reachability-variant",
        choices=(
            "observed",
            "t_pen",
            "t_int",
            "rho",
            "t_pen_t_int",
            "confidence_age",
            "reliability_gated",
        ),
    )
    parser.add_argument("--resume")
    parser.add_argument(
        "--initialize-from",
        help="compatible parent checkpoint used for a new curriculum phase",
    )
    parser.add_argument(
        "--transfer-mode",
        choices=("none", "actor_only", "actor_and_critic"),
        default="none",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing run directory; cannot be combined with --resume",
    )
    return parser


def main() -> int:
    """Load configs, apply explicit CLI overrides, and train."""
    args = build_parser().parse_args()
    learning = load_training_config(args.learning_config)
    if learning.oracle_reachability_features:
        raise ValueError(
            "oracle reachability is diagnostic-only; use train_oracle_reachability_diagnostic"
        )
    for field, value in (
        ("seed", args.seed),
        ("total_environment_steps", args.total_steps),
        ("device", args.device),
        ("num_envs", args.num_envs),
        ("tensorboard", args.tensorboard),
        ("actor_encoder", args.actor_encoder),
        ("critic_encoder", args.critic_encoder),
        ("reachability_variant", args.reachability_variant),
    ):
        if value is not None:
            setattr(learning, field, value)
    environment = load_config(args.env_config)
    trainer = Trainer(
        learning,
        environment,
        args.run_name,
        resume=args.resume,
        overwrite=args.overwrite,
        initialize_from=args.initialize_from,
        transfer_mode=args.transfer_mode,
        show_progress=args.progress,
    )
    result = trainer.train()
    if args.plot_training:
        from uav_swarm_defense.learning.visualization import plot_run_training

        result["training_visualizations"] = [
            str(path) for path in plot_run_training(trainer.run_directory)
        ]
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
