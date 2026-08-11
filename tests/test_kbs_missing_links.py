from __future__ import annotations

from pathlib import Path

import torch
import yaml

from scripts.kbs import generate_artifacts
from scripts.kbs.common import CONDITIONS, run_name
from scripts.kbs.train_condition import command
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.learning.config import load_training_config
from uav_swarm_defense.networks.actor_factory import build_actor


def test_kbs_configs_follow_canonical_stage3_protocol() -> None:
    reference = load_training_config("configs/learning/stage3_relation_distance.yaml")
    controlled_fields = (
        "algorithm",
        "critic_variant",
        "num_envs",
        "rollout_steps",
        "update_epochs",
        "num_minibatches",
        "actor_learning_rate",
        "critic_learning_rate",
        "minimum_learning_rate",
        "gamma",
        "gae_lambda",
        "clip_coefficient",
        "value_clip_coefficient",
        "entropy_coefficient",
        "value_loss_coefficient",
        "max_gradient_norm",
        "evaluation_interval",
        "evaluation_episodes",
        "validation_seed_file",
        "final_test_seed_file",
        "checkpoint_interval",
    )
    for config_path in CONDITIONS.values():
        config = load_training_config(config_path)
        assert config.critic_encoder in {"m2_team_value", "graph_team_value"}
        assert config.experiment_protocol == "configs/kbs_canonical_protocol.yaml"
        for field in controlled_fields:
            assert getattr(config, field) == getattr(reference, field), (config_path, field)
        assert config.checkpoint_selection == reference.checkpoint_selection


def test_geometry_only_actor_ignores_derived_attacker_features() -> None:
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    config = load_training_config("configs/kbs/distance_geometry_only_m2.yaml")
    actor = build_actor(372, 2, config, environment).eval()
    observations = torch.zeros(2, 372)
    attacker_start = 14 + 4 * 12 + 4
    attacker_mask_start = attacker_start + 20 * 14
    observations[:, attacker_start : attacker_start + 7] = torch.tensor(
        [0.1, -0.2, 0.3, -0.4, 0.2, 0.5, 0.8]
    )
    observations[:, attacker_start + 10 : attacker_start + 14] = torch.tensor([1.0, 0.2, 0.1, 1.0])
    observations[:, attacker_mask_start] = 1.0
    observations[1, attacker_start + 7 : attacker_start + 10] = torch.tensor([0.9, 0.1, -0.7])
    with torch.no_grad():
        actions = actor.deterministic(observations)
    torch.testing.assert_close(actions[0], actions[1])


def test_kbs_training_command_is_foreground_and_transfers_final_phase() -> None:
    bridge = command("flat_m2", "bridge", 0)
    final = command("flat_m2", "final", 0)
    forbidden = {"nohup", "tmux", "screen", "&", "disown"}
    assert forbidden.isdisjoint(bridge)
    assert forbidden.isdisjoint(final)
    assert "--initialize-from" not in bridge
    assert "--initialize-from" in final
    assert "--transfer-mode" in final
    assert run_name("flat_m2", "final", 0) in final


def test_canonical_protocol_lists_disjoint_seed_manifests() -> None:
    protocol = yaml.safe_load(Path("configs/kbs_canonical_protocol.yaml").read_text())
    validation = set(yaml.safe_load(Path(protocol["validation"]["seed_file"]).read_text()))
    common = set(yaml.safe_load(Path(protocol["test"]["common_test_seed_file"]).read_text()))
    ood = set(yaml.safe_load(Path(protocol["test"]["ood_seed_file"]).read_text()))
    assert validation.isdisjoint(common)
    assert validation.isdisjoint(ood)
    assert common.isdisjoint(ood)


def test_generated_kbs_latex_tables_escape_content_and_terminate_rows(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setattr(generate_artifacts, "TABLE_DIR", tmp_path)
    generate_artifacts._write_table(
        "example",
        [{"method": "Distance_Actor", "95%_CI": "[0.776, 0.899]"}],
        "Five-seed result.",
        "tab:example",
    )

    latex = (tmp_path / "example.tex").read_text(encoding="utf-8")
    assert "method & 95\\% CI \\\\\n" in latex
    assert "Distance\\_Actor & [0.776, 0.899] \\\\\n" in latex
