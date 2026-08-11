"""Inspect a Stage 3 graph feature schema and parameter allocation."""

from __future__ import annotations

import argparse
import json

import torch

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.checkpoint_schema import graph_checkpoint_schema
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import build_algorithm


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--learning-config", required=True)
    parser.add_argument("--env-config", required=True)
    args = parser.parse_args()
    learning = load_training_config(args.learning_config)
    environment = load_config(args.env_config)
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    algorithm = build_algorithm(
        learning,
        adapter.flat_dim,
        env.state().shape[0],
        adapter.layout.ego_dim,
        torch.device("cpu"),
        environment.defenders.max_count,
        environment.attackers.max_count,
        environment,
    )
    encoder = getattr(algorithm.actor, "encoder", None)
    actor_encoder_parameters = (
        sum(parameter.numel() for parameter in encoder.parameters())
        if isinstance(encoder, torch.nn.Module)
        else 0
    )
    result = {
        "graph_schema": graph_checkpoint_schema(learning, environment),
        "capacity": {
            "defenders": environment.defenders.max_count,
            "attackers": environment.attackers.max_count,
        },
        "parameters": {
            "actor_encoder": actor_encoder_parameters,
            "actor_head": sum(parameter.numel() for parameter in algorithm.actor.parameters())
            - actor_encoder_parameters,
            "critic": sum(parameter.numel() for parameter in algorithm.critic.parameters()),
            "total_trainable": sum(
                parameter.numel()
                for module in (algorithm.actor, algorithm.critic)
                for parameter in module.parameters()
            ),
        },
    }
    env.close()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
