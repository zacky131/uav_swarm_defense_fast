"""Transfer compatibility contract for the Stage 2.7 bridge and final task."""

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.compatibility import observation_layout_hash
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter


def test_fixed_layout_transfer_compatibility() -> None:
    bridge = UAVSwarmDefenseParallelEnv(load_config("configs/stage2/fixed_layout_curriculum.yaml"))
    mixed = UAVSwarmDefenseParallelEnv(
        load_config("configs/stage2/fixed_layout_mixed_curriculum.yaml")
    )
    final = UAVSwarmDefenseParallelEnv(load_config("configs/stage2/fixed_team_multi_wave.yaml"))
    bridge_adapter = ObservationAdapter(bridge.observation_space(bridge.possible_agents[0]))
    mixed_adapter = ObservationAdapter(mixed.observation_space(mixed.possible_agents[0]))
    final_adapter = ObservationAdapter(final.observation_space(final.possible_agents[0]))
    bridge_action = bridge.action_space(bridge.possible_agents[0])
    final_action = final.action_space(final.possible_agents[0])

    assert bridge_adapter.layout == final_adapter.layout
    assert mixed_adapter.layout == final_adapter.layout
    assert observation_layout_hash(bridge_adapter.layout.to_dict()) == observation_layout_hash(
        final_adapter.layout.to_dict()
    )
    assert bridge_adapter.flat_dim == final_adapter.flat_dim
    assert bridge_adapter.layout.ego_dim == final_adapter.layout.ego_dim
    assert bridge.state().shape == final.state().shape
    assert mixed.state().shape == final.state().shape
    assert bridge_action.shape == final_action.shape == (2,)
    assert bridge.config.defenders.max_count == final.config.defenders.max_count == 4
    assert bridge.config.attackers.max_count == final.config.attackers.max_count == 20
    assert bridge.config.action.profile == final.config.action.profile == "motion"
    assert not bridge.config.action.allow_activation
    assert not final.config.action.allow_activation
    bridge.close()
    mixed.close()
    final.close()
