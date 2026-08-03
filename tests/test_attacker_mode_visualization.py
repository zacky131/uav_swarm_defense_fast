"""Tests for the reproducible attacker-mode GIF sample generator."""

from __future__ import annotations

import json

import numpy as np

from uav_swarm_defense.cli.visualize_attacker_modes import (
    ATTACKER_MODES,
    config_for_attacker_mode,
    generate_samples,
)


def test_mode_config_replaces_every_fixed_spawn(easy_config: object) -> None:
    mode_config = config_for_attacker_mode(easy_config, "reactive")

    assert mode_config.attackers.strategy == "reactive"
    assert {spawn.strategy for spawn in mode_config.spawn.fixed} == {"reactive"}
    assert mode_config.scenario.name.endswith("_reactive")
    assert easy_config.attackers.strategy == "direct"
    assert {spawn.strategy for spawn in easy_config.spawn.fixed} == {"direct"}


def test_generator_writes_one_auditable_gif(tmp_path: object, easy_config: object) -> None:
    config = easy_config.model_copy(deep=True)
    config.simulation.max_steps = 2
    config.rendering.width = 160
    config.rendering.height = 120

    output = tmp_path / "samples"
    manifest = generate_samples(
        base_config=config,
        base_config_label="configs/easy_debug.yaml",
        output_dir=output,
        modes=["direct"],
        policy_name="assignment",
        seed=5,
        fps=5,
        frame_stride=2,
        overwrite=False,
    )

    gif = output / "direct.gif"
    assert gif.read_bytes()[:6] in {b"GIF87a", b"GIF89a"}
    assert (output / "direct.resolved.json").is_file()
    assert (output / "README.md").is_file()
    saved_manifest = json.loads((output / "manifest.json").read_text())
    assert saved_manifest == manifest
    assert saved_manifest["samples"]["direct"]["frames"] == 2
    assert np.isfinite(
        saved_manifest["samples"]["direct"]["metrics"]["deterministic_policy_return"]
    )
    assert set(ATTACKER_MODES) == {
        "direct",
        "reactive",
        "apollonius_approx",
        "coordinated_split",
    }
