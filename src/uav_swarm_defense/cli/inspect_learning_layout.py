"""Print transfer-relevant actor, state, entity, and action dimensions."""

from __future__ import annotations

import argparse
import json

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.compatibility import observation_layout_hash
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def main() -> int:
    """Inspect one environment's complete Stage 2 learning layout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-config", required=True)
    args = parser.parse_args()
    config = load_config(args.env_config)
    env = UAVSwarmDefenseParallelEnv(config)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    action_space = env.action_space(env.possible_agents[0])
    if action_space.shape is None:
        raise ValueError("learning action space must have a fixed shape")
    result = {
        "flat_actor_observation_dimension": adapter.flat_dim,
        "ego_dimension": adapter.layout.ego_dim,
        "centralized_state_dimension": int(env.state().shape[0]),
        "action_dimension": int(action_space.shape[0]),
        "max_defenders": config.defenders.max_count,
        "max_attacker_slots": config.attackers.max_count,
        "observation_layout_hash": observation_layout_hash(adapter.layout.to_dict()),
    }
    env.close()
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
