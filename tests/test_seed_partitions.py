"""Validation and final-test seed separation."""

from pathlib import Path

import pytest

from uav_swarm_defense.learning.seeds import load_seed_file, validate_seed_partitions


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
