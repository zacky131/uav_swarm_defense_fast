"""Delayed and lossy communication determinism."""

import numpy as np

from uav_swarm_defense.config.models import CommunicationConfig
from uav_swarm_defense.envs.communication import CommunicationChannel
from uav_swarm_defense.envs.state import DefenderState


def active_defenders() -> DefenderState:
    state = DefenderState.allocate(2)
    state.active_mask[:] = True
    state.energy[:] = 1
    return state


def test_delayed_messages_arrive_at_exact_step() -> None:
    channel = CommunicationChannel(
        CommunicationConfig(mode="fully_connected", top_k=1, delay_steps=2), 2
    )
    rng = np.random.default_rng(1)
    assert not channel.exchange(active_defenders(), 0, rng)[1].any()
    assert not channel.exchange(active_defenders(), 1, rng)[1].any()
    assert np.all(channel.exchange(active_defenders(), 2, rng)[1] == 1)


def test_packet_loss_is_seed_deterministic() -> None:
    config = CommunicationConfig(mode="fully_connected", top_k=1, packet_loss_probability=0.5)
    first, second = CommunicationChannel(config, 2), CommunicationChannel(config, 2)
    first.exchange(active_defenders(), 0, np.random.default_rng(9))
    second.exchange(active_defenders(), 0, np.random.default_rng(9))
    assert first.stats == second.stats
