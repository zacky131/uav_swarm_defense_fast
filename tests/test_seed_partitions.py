"""Validation and final-test seed separation."""

from pathlib import Path

import pytest

from uav_swarm_defense.learning.seeds import (
    load_seed_file,
    reject_stage4_test_partition,
    require_checkpoint_selection_partition,
    validate_seed_partitions,
)


def test_seed_files_are_unique_and_disjoint(tmp_path: Path) -> None:
    source = tmp_path / "seeds.json"
    source.write_text("[1, 2, 3]", encoding="utf-8")
    assert load_seed_file(source, minimum_count=3) == [1, 2, 3]
    validate_seed_partitions([1, 2], [3, 4])
    with pytest.raises(ValueError, match="overlap"):
        validate_seed_partitions([1, 2], [2, 3])


def test_duplicate_seed_file_is_rejected(tmp_path: Path) -> None:
    source = tmp_path / "duplicates.json"
    source.write_text("[1, 1]", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_seed_file(source)


def test_stage27_freeze_test_partition_is_disjoint() -> None:
    validation = load_seed_file("configs/evaluation/fixed_team_validation_seeds.json")
    freeze_test = load_seed_file("configs/evaluation/fixed_team_freeze_test_seeds.json")
    exposed_test = load_seed_file("configs/evaluation/fixed_team_test_seeds.json")
    validate_seed_partitions(validation, freeze_test)
    validate_seed_partitions(exposed_test, freeze_test)
    assert len(validation) >= 30
    assert len(freeze_test) >= 50


def test_stage3_partitions_are_new_unique_and_pairwise_disjoint() -> None:
    paths = [
        "configs/evaluation/stage3_development_seeds.json",
        "configs/evaluation/stage3_validation_seeds.json",
        "configs/evaluation/stage3_sealed_test_seeds.json",
        "configs/evaluation/stage3_ood_test_seeds.json",
    ]
    partitions = [load_seed_file(path) for path in paths]
    assert [len(values) for values in partitions] == [30, 50, 100, 100]
    for first_index, first in enumerate(partitions):
        for second in partitions[first_index + 1 :]:
            validate_seed_partitions(first, second)
    observed_stage27 = load_seed_file("configs/evaluation/fixed_team_freeze_test_seeds.json")
    for partition in partitions:
        validate_seed_partitions(observed_stage27, partition)


def test_stage4_partitions_are_unique_pairwise_disjoint_and_new() -> None:
    paths = [
        "configs/evaluation/stage4_development_seeds.json",
        "configs/evaluation/stage4_validation_seeds.json",
        "configs/evaluation/stage4_confirmation_test_seeds.json",
        "configs/evaluation/stage4_safety_test_seeds.json",
        "configs/evaluation/stage4_ood_test_seeds.json",
    ]
    partitions = [load_seed_file(path) for path in paths]
    assert [len(values) for values in partitions] == [30, 50, 100, 100, 100]
    for first_index, first in enumerate(partitions):
        for second in partitions[first_index + 1 :]:
            validate_seed_partitions(first, second)
    older_paths = [
        "configs/evaluation/fixed_team_freeze_test_seeds.json",
        "configs/evaluation/stage3_development_seeds.json",
        "configs/evaluation/stage3_validation_seeds.json",
        "configs/evaluation/stage3_sealed_test_seeds.json",
        "configs/evaluation/stage3_ood_test_seeds.json",
    ]
    older = [seed for path in older_paths for seed in load_seed_file(path)]
    for partition in partitions:
        validate_seed_partitions(older, partition)


@pytest.mark.parametrize(
    "name",
    [
        "stage4_confirmation_test_seeds.json",
        "stage4_safety_test_seeds.json",
        "stage4_ood_test_seeds.json",
    ],
)
def test_stage4_trainer_cannot_access_test_partitions(name: str) -> None:
    with pytest.raises(ValueError, match="cannot access sealed"):
        reject_stage4_test_partition(Path("configs/evaluation") / name, "trainer")


def test_stage4_checkpoint_selection_requires_validation_partition() -> None:
    require_checkpoint_selection_partition("configs/evaluation/stage4_validation_seeds.json")
    with pytest.raises(ValueError, match="requires the Stage 4 validation"):
        require_checkpoint_selection_partition(
            "configs/evaluation/stage4_confirmation_test_seeds.json"
        )


def test_stage4b_partitions_are_unique_pairwise_disjoint_and_new() -> None:
    paths = [
        "configs/evaluation/stage4b_development_seeds.json",
        "configs/evaluation/stage4b_validation_seeds.json",
        "configs/evaluation/stage4b_sealed_test_seeds.json",
        "configs/evaluation/stage4b_ood_seeds.json",
    ]
    partitions = [load_seed_file(path) for path in paths]
    assert [len(values) for values in partitions] == [30, 50, 100, 100]
    for first_index, first in enumerate(partitions):
        for second in partitions[first_index + 1 :]:
            validate_seed_partitions(first, second)
    older_paths = [
        "configs/evaluation/stage3_development_seeds.json",
        "configs/evaluation/stage3_validation_seeds.json",
        "configs/evaluation/stage3_sealed_test_seeds.json",
        "configs/evaluation/stage3_ood_test_seeds.json",
        "configs/evaluation/stage4_development_seeds.json",
        "configs/evaluation/stage4_validation_seeds.json",
        "configs/evaluation/stage4_confirmation_test_seeds.json",
        "configs/evaluation/stage4_safety_test_seeds.json",
        "configs/evaluation/stage4_ood_test_seeds.json",
    ]
    older = [seed for path in older_paths for seed in load_seed_file(path)]
    for partition in partitions:
        validate_seed_partitions(older, partition)


@pytest.mark.parametrize(
    "name",
    ["stage4b_sealed_test_seeds.json", "stage4b_ood_seeds.json"],
)
def test_stage4b_trainer_cannot_access_test_partitions(name: str) -> None:
    with pytest.raises(ValueError, match="cannot access sealed"):
        reject_stage4_test_partition(Path("configs/evaluation") / name, "trainer")


def test_stage4b_checkpoint_selection_requires_validation_partition() -> None:
    require_checkpoint_selection_partition("configs/evaluation/stage4b_validation_seeds.json")
    with pytest.raises(ValueError, match="requires the Stage 4 validation partition"):
        require_checkpoint_selection_partition("configs/evaluation/stage4b_sealed_test_seeds.json")


def test_stage4c_partitions_are_unique_pairwise_disjoint_and_new() -> None:
    paths = [
        "configs/evaluation/stage4c_development_seeds.json",
        "configs/evaluation/stage4c_validation_seeds.json",
        "configs/evaluation/stage4c_sealed_test_seeds.json",
        "configs/evaluation/stage4c_ood_seeds.json",
    ]
    partitions = [load_seed_file(path) for path in paths]
    assert [len(values) for values in partitions] == [30, 50, 100, 100]
    for index, left in enumerate(partitions):
        for right in partitions[index + 1 :]:
            assert not set(left) & set(right)
    prior = set()
    for path in Path("configs/evaluation").glob("stage[34]*_seeds.json"):
        if path.as_posix() not in paths:
            prior.update(load_seed_file(path))
    assert not prior & set().union(*(set(values) for values in partitions))


@pytest.mark.parametrize(
    "name",
    ["stage4c_sealed_test_seeds.json", "stage4c_ood_seeds.json"],
)
def test_stage4c_trainer_cannot_access_test_partitions(name: str) -> None:
    with pytest.raises(ValueError, match="cannot access sealed"):
        reject_stage4_test_partition(Path("configs/evaluation") / name, "trainer")


def test_stage4c_checkpoint_selection_requires_validation_partition() -> None:
    require_checkpoint_selection_partition("configs/evaluation/stage4c_validation_seeds.json")
    with pytest.raises(ValueError, match="requires"):
        require_checkpoint_selection_partition("configs/evaluation/stage4c_sealed_test_seeds.json")
