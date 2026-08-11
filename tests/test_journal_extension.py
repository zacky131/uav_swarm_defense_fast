"""Journal scalability-extension guards and mixed-population invariants."""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.artifacts import completed_evaluation_output
from uav_swarm_defense.evaluation.journal_protocol import (
    JOURNAL_PROTOCOL_VERSION,
    load_journal_freeze_manifest,
)
from uav_swarm_defense.learning.config import TrainingConfig, load_training_config
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    reject_stage4_test_partition,
    require_checkpoint_selection_partition,
    require_journal_partition,
)
from uav_swarm_defense.vector_env.synchronous import SynchronousVectorEnv

JOURNAL_SEEDS = [
    "configs/evaluation/journal_dev_seeds.json",
    "configs/evaluation/journal_validation_seeds.json",
    "configs/evaluation/journal_test_seeds.json",
    "configs/evaluation/journal_ood_seeds.json",
]


def test_journal_partitions_are_disjoint_from_all_prior_partitions() -> None:
    journal = [load_seed_file(path) for path in JOURNAL_SEEDS]
    assert [len(values) for values in journal] == [30, 50, 100, 100]
    for index, left in enumerate(journal):
        for right in journal[index + 1 :]:
            assert not set(left) & set(right)
    prior = set()
    journal_names = {Path(path).name for path in JOURNAL_SEEDS}
    for path in Path("configs/evaluation").glob("*.json"):
        if path.name not in journal_names:
            prior.update(load_seed_file(path))
    assert not prior & set().union(*(set(values) for values in journal))


def test_repository_scripts_prefer_local_source_without_pythonpath() -> None:
    environment = dict(os.environ)
    environment.pop("PYTHONPATH", None)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import pathlib, scripts, uav_swarm_defense; "
                "print(pathlib.Path(uav_swarm_defense.__file__).resolve())"
            ),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    )
    imported = Path(result.stdout.strip())
    assert imported.is_relative_to(Path.cwd().resolve() / "src")


def test_journal_training_cannot_read_test_or_ood() -> None:
    require_checkpoint_selection_partition("configs/evaluation/journal_validation_seeds.json")
    for name in ("journal_test_seeds.json", "journal_ood_seeds.json"):
        with pytest.raises(ValueError, match="protected journal"):
            reject_stage4_test_partition(Path("configs/evaluation") / name, "trainer")
        with pytest.raises(ValueError, match="journal validation"):
            require_checkpoint_selection_partition(Path("configs/evaluation") / name)


def test_protected_partition_requires_completed_freeze(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="freeze"):
        require_journal_partition("configs/evaluation/journal_test_seeds.json", "test")
    manifest = tmp_path / "freeze.json"
    manifest.write_text(json.dumps({"status": "frozen"}), encoding="utf-8")
    assert (
        len(
            require_journal_partition(
                "configs/evaluation/journal_test_seeds.json", "test", manifest
            )
        )
        == 100
    )


def test_journal_script_rejects_v1_freeze_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "freeze.json"
    manifest.write_text(json.dumps({"status": "frozen"}), encoding="utf-8")
    with pytest.raises(ValueError, match="incompatible journal protocol"):
        load_journal_freeze_manifest(manifest)


def test_journal_script_accepts_v2_freeze_manifest(tmp_path: Path) -> None:
    manifest = tmp_path / "freeze.json"
    manifest.write_text(
        json.dumps(
            {
                "status": "frozen",
                "journal_protocol_version": JOURNAL_PROTOCOL_VERSION,
            }
        ),
        encoding="utf-8",
    )
    assert load_journal_freeze_manifest(manifest)["status"] == "frozen"


def test_completed_evaluation_output_requires_exact_seeds_and_metadata(
    tmp_path: Path,
) -> None:
    target = tmp_path / "evaluation"
    target.mkdir()
    with (target / "episode_metrics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=["episode_seed", "interception_rate"])
        writer.writeheader()
        writer.writerows(
            [
                {"episode_seed": 10, "interception_rate": 0.5},
                {"episode_seed": 11, "interception_rate": 0.75},
            ]
        )
    (target / "aggregate_metrics.json").write_text(json.dumps({"episodes": 2.0}), encoding="utf-8")
    (target / "journal_metadata.json").write_text(
        json.dumps({"method": "distance", "training_seed": 0}), encoding="utf-8"
    )
    (target / "resolved_environment_config.json").write_text(
        json.dumps({"scenario": "test"}), encoding="utf-8"
    )
    expected = {"method": "distance", "training_seed": 0}
    assert completed_evaluation_output(target, [10, 11], expected)
    assert not completed_evaluation_output(target, [11, 10], expected)
    assert not completed_evaluation_output(
        target, [10, 11], {"method": "deepsets", "training_seed": 0}
    )


def test_mixed_learning_configs_hide_protected_partitions() -> None:
    for method in (
        "distance",
        "relation_full",
        "deepsets",
        "reachability_topk",
        "m2",
        "flat_ippo",
    ):
        config = load_training_config(f"configs/journal_extension/learning_mixed_{method}.yaml")
        assert config.final_test_seed_file is None
        assert Path(str(config.validation_seed_file)).name == "journal_validation_seeds.json"
        assert len(config.training_population_config_files) == 4
        assert config.experiment_protocol == JOURNAL_PROTOCOL_VERSION


def test_training_config_requires_both_population_lists() -> None:
    with pytest.raises(ValueError, match="requires both"):
        TrainingConfig(training_population_config_files=["population.yaml"])


def test_mixed_vector_has_stable_capacity_and_balanced_initial_slots() -> None:
    configs = [
        load_config(f"configs/journal_extension/population_{name}.yaml")
        for name in ("3d8a", "4d12a", "5d16a", "6d24a")
    ]
    vector = SynchronousVectorEnv(configs[0], 4, population_configs=configs)
    reset = vector.reset([1, 2, 3, 4])
    assert reset.observations.shape[:2] == (4, 8)
    assert [int(mask.sum()) for mask in reset.active_masks] == [3, 4, 5, 6]
    assert {
        (env.config.defenders.max_count, env.config.attackers.max_count) for env in vector.envs
    } == {(8, 40)}
    vector.close()


@pytest.mark.parametrize(
    ("population", "active_count"),
    [("3d8a", 3), ("4d12a", 4), ("5d16a", 5), ("6d24a", 6)],
)
def test_active_defenders_span_line_by_active_count(
    population: str, active_count: int
) -> None:
    config = load_config(f"configs/journal_extension/population_{population}.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    env.reset(seed=9123)
    expected = np.linspace(-36.0, 36.0, active_count, dtype=np.float32)
    actual = env._state.defenders.positions[:active_count, 1]
    np.testing.assert_allclose(actual, expected, atol=0.051, rtol=0.0)
    assert np.all(env._state.defenders.positions[active_count:, 1] == 0.0)
    env.close()


def test_padded_and_stage3_flat_4d12_initial_geometry_match() -> None:
    padded = UAVSwarmDefenseParallelEnv(
        load_config("configs/journal_extension/population_4d12a.yaml")
    )
    stage3_flat = UAVSwarmDefenseParallelEnv(
        load_config("configs/journal_extension/population_4d12a_stage3_flat.yaml")
    )
    padded.reset(seed=9271)
    stage3_flat.reset(seed=9271)
    np.testing.assert_array_equal(
        padded._state.defenders.positions[:4],
        stage3_flat._state.defenders.positions[:4],
    )
    padded.close()
    stage3_flat.close()


def test_stage3_flat_4d12_compatibility_layout_is_exact() -> None:
    config = load_config("configs/journal_extension/population_4d12a_stage3_flat.yaml")
    env = UAVSwarmDefenseParallelEnv(config)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    assert config.defenders.max_count == 4
    assert config.attackers.max_count == 20
    assert config.attackers.episode_total == 12
    assert adapter.flat_dim == 372
    env.close()


def test_mixed_vector_rotates_population_after_auto_reset() -> None:
    configs = [
        load_config(f"configs/journal_extension/population_{name}.yaml").model_copy(deep=True)
        for name in ("3d8a", "4d12a")
    ]
    for config in configs:
        config.simulation.max_steps = 1
    vector = SynchronousVectorEnv(configs[0], 1, population_configs=configs)
    vector.reset([10])
    vector.step(np.zeros((1, 8, 2), np.float32))
    assert vector.envs[0].config.defenders.initial_active_count == 4
    assert vector.envs[0].config.attackers.episode_total == 12
    vector.close()


def test_observation_delay_is_sensor_delay_not_communication_delay() -> None:
    config = load_config("configs/journal_extension/ood_observation_delay.yaml")
    config.sensor.range = 200.0
    config.simulation.max_steps = 5
    assert config.sensor.observation_delay_steps == 2
    assert config.communication.delay_steps == 0
    env = UAVSwarmDefenseParallelEnv(config)
    observations, _ = env.reset(seed=1)
    assert not observations[env.possible_agents[0]]["attacker_mask"].any()
    actions = {agent: np.zeros(2, np.float32) for agent in env.agents}
    observations, _, _, _, _ = env.step(actions)
    assert not observations[env.possible_agents[0]]["attacker_mask"].any()
    observations, _, _, _, _ = env.step(actions)
    assert observations[env.possible_agents[0]]["attacker_mask"].any()
    env.close()
