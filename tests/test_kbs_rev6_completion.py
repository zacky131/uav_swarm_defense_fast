"""Regression tests for the evaluation-only Rev6 diagnostics."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from scripts.kbs.generate_rev6_completion import pairwise_cosine_disagreement
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.actor_factory import build_actor
from uav_swarm_defense.networks.encoded_actor import EncodedActor
from uav_swarm_defense.networks.relation_actor import RelationActorEncoder

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize(
    "learning_path",
    ("configs/kbs/topk_k4.yaml", "configs/kbs/topk_all_valid.yaml"),
)
def test_message_logging_is_action_invariant_and_nearest_override_is_per_type(
    learning_path: str,
) -> None:
    environment = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    learning = load_training_config(ROOT / learning_path)
    env = UAVSwarmDefenseParallelEnv(environment)
    try:
        observations, _ = env.reset(seed=6200)
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
        actor = build_actor(adapter.flat_dim, 2, learning, environment)
        assert isinstance(actor, EncodedActor)
        assert isinstance(actor.encoder, RelationActorEncoder)

        ordinary = actor.deterministic(flat)
        encoded, diagnostics = actor.encoder.forward_with_diagnostics(flat)
        logged = torch.tanh(actor.mean_network(encoded))
        assert torch.equal(ordinary, logged)
        assert diagnostics.dd_messages.shape[:2] == diagnostics.dd_mask.shape
        assert diagnostics.da_messages.shape[:2] == diagnostics.da_mask.shape

        _, nearest = actor.encoder.forward_with_diagnostics(flat, top_k_override=1)
        assert torch.all(nearest.dd_mask.sum(dim=-1) <= 1)
        assert torch.all(nearest.da_mask.sum(dim=-1) <= 1)
    finally:
        env.close()


def test_pairwise_disagreement_is_undefined_for_single_relation() -> None:
    assert pairwise_cosine_disagreement(torch.ones(1, 8)) is None
    aligned = torch.tensor([[1.0, 0.0], [2.0, 0.0]])
    opposed = torch.tensor([[1.0, 0.0], [-1.0, 0.0]])
    assert pairwise_cosine_disagreement(aligned) == pytest.approx(0.0)
    assert pairwise_cosine_disagreement(opposed) == pytest.approx(2.0)
