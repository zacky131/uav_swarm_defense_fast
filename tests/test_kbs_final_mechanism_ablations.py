"""Regression tests for the final random-k1 and shared-message ablations."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.kbs.final_mechanism_ablations_common import (
    METHODS,
    OUTPUT_ROOT,
    complete_or_absent,
    complete_training,
    require_protocol_freeze,
)
from scripts.kbs.generate_final_mechanism_artifacts import finalize
from scripts.kbs.train_final_mechanism_ablation import command
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.graph_learning.local_edges import (
    build_local_actor_graph,
    deterministic_uniform_valid_mask,
)
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.graph_learning.schema import GraphFeatureSpec
from uav_swarm_defense.learning.checkpointing import make_checkpoint, save_checkpoint
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.trainer import build_algorithm
from uav_swarm_defense.networks.actor_factory import build_actor
from uav_swarm_defense.networks.graph_blocks import RelationUpdateBlock
from uav_swarm_defense.networks.relation_actor import RelationActorEncoder

ROOT = Path(__file__).resolve().parents[1]


def _selection(seed: int, stream: int = 0) -> torch.Tensor:
    mask = torch.tensor([[True, True, False, True]])
    features = torch.tensor(
        [[[0.1, 0.2], [0.3, -0.4], [99.0, 99.0], [-0.2, 0.7]]], dtype=torch.float32
    )
    context = torch.tensor([[0.2, -0.5, 0.8]], dtype=torch.float32)
    return deterministic_uniform_valid_mask(mask, features, context, seed, stream)


def test_random_k1_selects_exactly_one_valid_candidate_and_replays() -> None:
    first = _selection(17)
    assert first.sum().item() == 1
    assert not first[0, 2]
    assert torch.equal(first, _selection(17))
    assert any(not torch.equal(first, _selection(seed)) for seed in range(18, 50))


def test_random_k1_zero_valid_returns_zero_and_streams_are_independent() -> None:
    mask = torch.zeros((2, 4), dtype=torch.bool)
    features = torch.zeros((2, 4, 3))
    context = torch.zeros((2, 2))
    selected = deterministic_uniform_valid_mask(mask, features, context, 9, 0)
    assert not selected.any()
    assert any(not torch.equal(_selection(seed, 0), _selection(seed, 1)) for seed in range(100))


def test_random_k1_sampling_is_distributionally_uniform_over_controlled_seeds() -> None:
    counts = np.zeros(4, dtype=int)
    for seed in range(1200):
        counts[int(_selection(seed).nonzero()[0, 1])] += 1
    valid_counts = counts[[0, 1, 3]]
    expected = valid_counts.sum() / 3
    chi_square = float(np.sum((valid_counts - expected) ** 2 / expected))
    assert chi_square < 13.82  # p=0.001, df=2
    assert counts[2] == 0


def _actors() -> tuple[UAVSwarmDefenseParallelEnv, ObservationAdapter, dict[str, torch.nn.Module]]:
    environment = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    configs = {
        "canonical": "configs/kbs/topk_k1.yaml",
        "random": "configs/kbs_random_k1.yaml",
        "shared": "configs/kbs_untyped_k1.yaml",
    }
    actors = {
        name: build_actor(
            adapter.flat_dim,
            2,
            load_training_config(ROOT / path),
            environment,
        )
        for name, path in configs.items()
    }
    return env, adapter, actors


def test_actor_parameter_counts_and_shared_module_identity() -> None:
    env, _, actors = _actors()
    try:
        counts = {
            name: sum(parameter.numel() for parameter in actor.parameters())
            for name, actor in actors.items()
        }
        assert counts == {"canonical": 70164, "random": 70164, "shared": 55156}
        shared = actors["shared"].encoder
        canonical = actors["canonical"].encoder
        assert isinstance(shared, RelationActorEncoder)
        assert isinstance(canonical, RelationActorEncoder)
        assert type(shared.defender_encoder) is type(canonical.defender_encoder)
        assert type(shared.attacker_encoder) is type(canonical.attacker_encoder)
        assert type(shared.asset_encoder) is type(canonical.asset_encoder)
        for layer in shared.layers:
            assert layer.relation_edge_encoder("dd") is layer.relation_edge_encoder("da")
            assert layer.relation_message("dd") is layer.relation_message("da")
            assert not any("type" in name for name, _ in layer.named_parameters())
    finally:
        env.close()


def test_shared_relation_module_receives_gradients_from_both_types() -> None:
    block = RelationUpdateBlock(8, 4, 4, 5, "tanh", False, shared_relation_map=True)
    ego = torch.randn(2, 8)
    defenders = torch.randn(2, 3, 8)
    attackers = torch.randn(2, 4, 8)
    asset = torch.randn(2, 8)
    dd_edges = torch.randn(2, 3, 4)
    da_edges = torch.randn(2, 4, 4)
    none_dd = torch.zeros(2, 3, dtype=torch.bool)
    none_da = torch.zeros(2, 4, dtype=torch.bool)
    some_dd = torch.tensor([[True, False, False], [False, True, False]])
    some_da = torch.tensor([[False, True, False, False], [True, False, False, False]])
    block(ego, defenders, some_dd, attackers, none_da, asset, dd_edges, da_edges)[
        :, 0
    ].sum().backward()
    dd_gradient = sum(
        float(parameter.grad.abs().sum())
        for parameter in block.shared_message.parameters()
        if parameter.grad is not None
    )
    block.zero_grad(set_to_none=True)
    block(ego, defenders, none_dd, attackers, some_da, asset, dd_edges, da_edges)[
        :, 0
    ].sum().backward()
    da_gradient = sum(
        float(parameter.grad.abs().sum())
        for parameter in block.shared_message.parameters()
        if parameter.grad is not None
    )
    assert dd_gradient > 0
    assert da_gradient > 0


def test_shared_nearest_masks_match_canonical_and_random_shapes_match() -> None:
    env, adapter, actors = _actors()
    try:
        observations, _ = env.reset(seed=27)
        flat = torch.from_numpy(adapter.flatten_agents(observations, env.possible_agents))
        structured = structured_actor_batch_from_flat(flat, 4, 20)
        spec = GraphFeatureSpec.from_environment(env.config)
        canonical = build_local_actor_graph(structured, spec, "relation_distance", 1)
        shared = build_local_actor_graph(structured, spec, "relation_distance_shared", 1)
        random = build_local_actor_graph(structured, spec, "relation_distance_random", 1, 27)
        assert torch.equal(canonical.dd_edge_mask, shared.dd_edge_mask)
        assert torch.equal(canonical.da_edge_mask, shared.da_edge_mask)
        assert random.dd_edge_mask.shape == canonical.dd_edge_mask.shape
        assert random.da_edge_mask.shape == canonical.da_edge_mask.shape
        for actor in actors.values():
            actions = actor.deterministic(flat)
            assert actions.shape == (4, 2)
            assert torch.isfinite(actions).all()
    finally:
        env.close()


@pytest.mark.parametrize("method", tuple(METHODS))
def test_mechanism_actor_checkpoint_round_trip(method: str, tmp_path: Path) -> None:
    definition = METHODS[method]
    environment = load_config(ROOT / "configs/stage2/fixed_team_multi_wave.yaml")
    learning = load_training_config(ROOT / definition.config)
    learning.device = "cpu"
    env = UAVSwarmDefenseParallelEnv(environment)
    try:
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
        payload = make_checkpoint(
            algorithm, 16, learning, environment, adapter.layout.to_dict(), 0.0
        )
        destination = tmp_path / f"{method}.pt"
        save_checkpoint(destination, payload)
        restored = torch.load(destination, map_location="cpu", weights_only=False)
        assert restored["learning_config"]["actor_encoder"] == definition.actor_encoder
        assert set(restored["actor_state_dict"]) == set(payload["actor_state_dict"])
    finally:
        env.close()


def test_training_commands_are_two_phase_foreground_and_isolated() -> None:
    for method in METHODS:
        bridge = command(method, "bridge", 2)
        final = command(method, "final", 2)
        assert "200000" in bridge and "500000" in final
        assert "--initialize-from" in final and "--transfer-mode" in final
        assert OUTPUT_ROOT != ROOT / "outputs/kbs_final_two_issues"
        forbidden = {"nohup", "tmux", "screen", "&", "disown"}
        assert forbidden.isdisjoint(bridge)
        assert forbidden.isdisjoint(final)


def test_partial_evaluation_and_partial_final_table_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / "episode_metrics.csv").write_text("episode_seed\n1\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="refusing incomplete evaluation directory"):
        complete_or_absent(partial, [1, 2])
    import scripts.kbs.generate_final_mechanism_artifacts as artifacts

    monkeypatch.setattr(artifacts, "FIGURE_STEM", tmp_path / "missing_figure")
    with pytest.raises(RuntimeError, match="refusing partial Table 7"):
        finalize()


def test_incomplete_run_is_refused_and_complete_run_is_verified(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.kbs.common as common

    monkeypatch.setattr(common, "ROOT", tmp_path)
    name = "kbs_random_k1_bridge_seed0"
    run = tmp_path / "runs" / name
    run.mkdir(parents=True)
    with pytest.raises(RuntimeError, match="refusing incomplete run directory"):
        complete_training("random_k1", "bridge", 0)
    (run / "checkpoints").mkdir()
    for path in (
        run / "manifest.json",
        run / "evaluation_metrics.csv",
        run / "checkpoints/best_mission.pt",
        run / "checkpoints/latest.pt",
    ):
        path.write_text("complete\n", encoding="utf-8")
    (run / "training_metrics.csv").write_text("global_step\n200000\n", encoding="utf-8")
    assert complete_training("random_k1", "bridge", 0)


def test_protocol_manifest_hash_is_checked_before_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import scripts.kbs.final_mechanism_ablations_common as mechanism
    from scripts.kbs.final_strengthening_common import sha256

    frozen = tmp_path / "frozen.txt"
    frozen.write_text("original\n", encoding="utf-8")
    registry = tmp_path / "freeze.json"
    registry.write_text(
        json.dumps(
            {
                "training_seeds": [0, 1, 2, 3, 4],
                "files": [{"path": "frozen.txt", "sha256": sha256(frozen)}],
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(mechanism, "ROOT", tmp_path)
    monkeypatch.setattr(mechanism, "PROTOCOL_FREEZE_JSON", Path("freeze.json"))
    require_protocol_freeze()
    frozen.write_text("changed\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="frozen file changed"):
        require_protocol_freeze()
