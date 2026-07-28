"""Inspect Stage 2 checkpoint metadata without constructing an environment."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.config.models import EnvironmentConfig
from uav_swarm_defense.learning.checkpointing import load_checkpoint
from uav_swarm_defense.observations.spaces import centralized_state_size


def main() -> int:
    """Print architecture, dimensions, configuration, step, and best metric."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    checkpoint = load_checkpoint(args.checkpoint)
    learning = checkpoint["learning_config"]
    layout = checkpoint["observation_layout"]
    environment = EnvironmentConfig.model_validate(checkpoint["environment_config"])
    state_dim = centralized_state_size(environment)
    critic_variant = learning.get("critic_variant", "agent_conditioned")
    if checkpoint["algorithm"] == "ippo":
        critic_input_dim = layout["flat_dim"]
    elif critic_variant == "team_value":
        critic_input_dim = state_dim
    elif critic_variant == "entity_pooled":
        hidden_size = learning["hidden_sizes"][0]
        critic_input_dim = hidden_size * 3 + layout["ego_dim"]
    else:
        critic_input_dim = state_dim + layout["ego_dim"]
    summary = {
        "schema_version": checkpoint["schema_version"],
        "package_version": checkpoint["package_version"],
        "algorithm": checkpoint["algorithm"],
        "global_step": checkpoint["global_step"],
        "best_evaluation_metric": checkpoint["best_evaluation_metric"],
        "observation_dim": layout["flat_dim"],
        "actor_input_dim": layout["flat_dim"],
        "state_dim": state_dim,
        "ego_dim": layout["ego_dim"],
        "critic_variant": critic_variant,
        "critic_input_dim": critic_input_dim,
        "action_dim": checkpoint["action_space_description"]["shape"][0],
        "defender_capacity": environment.defenders.max_count,
        "attacker_capacity": environment.attackers.max_count,
        "scenario_name": environment.scenario.name,
        "training_seed": learning["seed"],
        "validation_seed_file": learning.get("validation_seed_file"),
        "hidden_sizes": learning["hidden_sizes"],
        "activation": learning["activation"],
        "action_space": checkpoint["action_space_description"],
        "best_evaluation_metrics": checkpoint.get("best_evaluation_metrics"),
        "transfer": checkpoint.get("transfer_metadata"),
    }
    print(json.dumps(summary, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
