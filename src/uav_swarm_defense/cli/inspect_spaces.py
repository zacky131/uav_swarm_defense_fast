"""Print stable environment, centralized-state, and graph dimensions."""

from __future__ import annotations

import argparse

from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph.builder import (
    ASSET_NODE_DIM,
    ATTACKER_ASSET_EDGE_DIM,
    ATTACKER_NODE_DIM,
    DA_EDGE_DIM,
    DD_EDGE_DIM,
    DEFENDER_NODE_DIM,
)


def main() -> int:
    """Inspect one resolved configuration."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    env = UAVSwarmDefenseParallelEnv(args.config)
    env.reset(seed=0)
    graph = env.graph()
    print(f"Action space: {env.action_space(env.possible_agents[0])}")
    print(f"Observation space: {env.observation_space(env.possible_agents[0])}")
    print(f"Centralized state shape: {env.state().shape}")
    print(
        "Graph dimensions: "
        f"defender_node={DEFENDER_NODE_DIM}, attacker_node={ATTACKER_NODE_DIM}, "
        f"asset_node={ASSET_NODE_DIM}, dd_edge={DD_EDGE_DIM}, da_edge={DA_EDGE_DIM}, "
        f"attacker_asset_edge={ATTACKER_ASSET_EDGE_DIM}"
    )
    print(
        f"Maximum entities: defenders={env.config.defenders.max_count}, "
        f"attackers={env.config.attackers.max_count}"
    )
    print(
        f"Current retained graph edges: dd={graph.dd_edge_index.shape[1]}, "
        f"da={graph.da_edge_index.shape[1]}, asset={graph.attacker_asset_edge_index.shape[1]}"
    )
    env.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
