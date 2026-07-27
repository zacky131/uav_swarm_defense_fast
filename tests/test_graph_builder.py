"""Graph dimensions, index safety, and deterministic pruning."""

import numpy as np

from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph.builder import DA_EDGE_DIM, DD_EDGE_DIM


def test_graph_dimensions_and_indexes(easy_config: object) -> None:
    env = UAVSwarmDefenseParallelEnv(easy_config)
    env.reset()
    graph = env.graph()
    assert graph.dd_edge_features.shape[1] == DD_EDGE_DIM
    assert graph.da_edge_features.shape[1] == DA_EDGE_DIM
    assert np.all(graph.dd_edge_index[0] < env.config.defenders.max_count)
    assert np.all(graph.da_edge_index[1] < env.config.attackers.max_count)


def test_graph_top_k_per_source(easy_config: object) -> None:
    config = easy_config.model_copy(deep=True)
    config.graph.pruning = "top_k_distance"
    config.graph.top_k = 1
    env = UAVSwarmDefenseParallelEnv(config)
    env.reset()
    env._state.attackers.active_mask[:] = True
    env._last_graph = None
    graph = env.graph()
    degree = np.bincount(graph.da_edge_index[0], minlength=config.defenders.max_count)
    assert np.all(degree <= 1)
