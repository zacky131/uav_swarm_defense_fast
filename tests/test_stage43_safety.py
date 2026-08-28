"""CBF/MPC safety intervention tests."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import uav_swarm_defense.safety.mpc_filter as mpc_module
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.safety.cbf_filter import (
    CBFConfig,
    CBFSafetyFilter,
    construct_cbf_constraints,
)
from uav_swarm_defense.safety.interfaces import SafetyResult, SafetyState, predict_one_step
from uav_swarm_defense.safety.metrics import ShieldMetrics
from uav_swarm_defense.safety.mpc_filter import MPCConfig, MPCSafetyFilter, rollout_unicycle


def _state(
    positions: list[list[float]],
    headings: list[float] | None = None,
    speeds: list[float] | None = None,
) -> SafetyState:
    environment = load_config("configs/stage2/fixed_team_multi_wave.yaml")
    count = len(positions)
    return SafetyState(
        np.asarray(positions, dtype=np.float64),
        np.asarray(headings if headings is not None else [0.0] * count),
        np.asarray(speeds if speeds is not None else [0.0] * count),
        np.ones(count, dtype=bool),
        environment.defenders,
        environment.arena,
        environment.simulation.dt,
    )


def test_cbf_constraint_construction() -> None:
    constraints = construct_cbf_constraints(
        _state([[10.0, 0.0], [12.0, 0.0]]),
        CBFConfig(),
    )
    pairs = [item for item in constraints if item.kind == "pair"]
    boundaries = [item for item in constraints if item.kind == "boundary"]
    assert len(pairs) == 1
    assert len(boundaries) == 8
    assert pairs[0].h == 4.0 - 1.6**2


def test_cbf_safe_command_under_head_on_approach() -> None:
    state = _state(
        [[10.0, 0.0], [12.0, 0.0]],
        headings=[0.0, np.pi],
        speeds=[4.0, 4.0],
    )
    raw = np.zeros((2, 2), dtype=np.float32)
    result = CBFSafetyFilter(CBFConfig(minimum_separation=1.0)).filter(raw, state)
    raw_position, _, _ = predict_one_step(raw, state)
    safe_position, _, _ = predict_one_step(result.commands, state)
    assert np.isfinite(result.commands).all()
    assert np.linalg.norm(safe_position[0] - safe_position[1]) >= np.linalg.norm(
        raw_position[0] - raw_position[1]
    )
    assert np.any(result.activated)


def test_cbf_is_noop_when_already_safe() -> None:
    state = _state([[10.0, -10.0], [10.0, 10.0]])
    command = np.asarray([[0.2, -0.1], [0.1, 0.2]], dtype=np.float32)
    result = CBFSafetyFilter().filter(command, state)
    assert result.status == "already_safe"
    assert np.array_equal(result.commands, command)
    assert not np.any(result.activated)


def test_cbf_infeasibility_uses_finite_fallback() -> None:
    state = _state([[10.0, 0.0], [10.0, 0.0]])
    result = CBFSafetyFilter(CBFConfig(minimum_separation=5.0, max_iterations=1)).filter(
        np.zeros((2, 2)), state
    )
    assert result.infeasible
    assert result.fallback_used
    assert np.isfinite(result.commands).all()


def test_mpc_dynamics_consistency() -> None:
    state = _state([[10.0, 0.0]], headings=[0.0], speeds=[3.0])
    command = np.asarray([[[0.5, 0.25]]], dtype=np.float64)
    positions, headings, speeds = rollout_unicycle(state, command)
    expected_position, expected_heading, expected_speed = predict_one_step(command[0], state)
    assert np.allclose(positions[1], expected_position)
    assert np.allclose(headings, expected_heading)
    assert np.allclose(speeds, expected_speed)


def test_mpc_action_bounds() -> None:
    state = _state([[10.0, 0.0], [10.2, 0.0]])
    result = MPCSafetyFilter(MPCConfig(horizon=2, max_iterations=2)).filter(
        np.asarray([[2.0, -2.0], [2.0, 2.0]]),
        state,
    )
    assert np.max(np.abs(result.commands)) <= 1.0
    assert np.isfinite(result.commands).all()


def test_mpc_deterministic_fallback(monkeypatch: object) -> None:
    state = _state([[10.0, 0.0], [10.0, 0.0]])

    def fail(*args: object, **kwargs: object) -> SimpleNamespace:
        del args, kwargs
        return SimpleNamespace(
            success=False,
            x=np.full(8, np.nan),
            message="forced failure",
        )

    monkeypatch.setattr(mpc_module, "minimize", fail)  # type: ignore[attr-defined]
    first = MPCSafetyFilter(MPCConfig(horizon=2)).filter(np.zeros((2, 2)), state)
    second = MPCSafetyFilter(MPCConfig(horizon=2)).filter(np.zeros((2, 2)), state)
    assert first.fallback_used and second.fallback_used
    assert np.array_equal(first.commands, second.commands)


def test_shield_correction_metrics() -> None:
    metrics = ShieldMetrics()
    metrics.observe(
        SafetyResult(
            commands=np.zeros((2, 2), dtype=np.float32),
            activated=np.asarray([True, False]),
            correction_norms=np.asarray([0.5, 0.0]),
            infeasible=True,
            fallback_used=True,
            latency_seconds=0.002,
            status="test",
        ),
        active_count=2,
    )
    values = metrics.to_dict()
    assert values["shield_activation_fraction"] == 0.5
    assert values["mean_action_correction_norm"] == 0.5
    assert values["infeasibility_rate"] == 1.0
    assert values["fallback_activation_rate"] == 1.0


def test_reward_penalty_bridge_sensitivity_is_explicit_and_ordered() -> None:
    baseline = load_config("configs/stage2/fixed_layout_mixed_curriculum.yaml").model_dump(
        mode="json"
    )
    baseline.pop("reward")
    baseline["scenario"].pop("name")
    weights = []
    for name in ("low", "medium", "high"):
        config = load_config(f"configs/stage2/stage4_penalty_{name}_bridge.yaml")
        weights.append((config.reward.collision, config.reward.boundary))
        assert config.reward.team_share == 1.0
        controlled = config.model_dump(mode="json")
        controlled.pop("reward")
        controlled["scenario"].pop("name")
        assert controlled == baseline
    assert weights == [(0.2, 0.1), (0.5, 0.25), (1.0, 0.5)]


def test_reward_penalty_retention_hash_matches_validation_screen() -> None:
    marker_path = Path("reports/stage43_reward_retention.json")
    if not marker_path.is_file():
        pytest.skip("generated Stage 4 retention evidence is not included in a code-only clone")
    marker = json.loads(marker_path.read_text(encoding="utf-8"))
    summary = Path(marker["validation_summary_path"])
    if not summary.is_file():
        pytest.skip("generated Stage 4 validation output is not included in a code-only clone")
    assert hashlib.sha256(summary.read_bytes()).hexdigest() == marker["validation_summary_sha256"]
    assert marker["selection_partition"] == "stage4_validation_seeds"
    assert marker["safety_test_opened"] is False


def test_safety_test_launcher_is_bounded_and_resumable() -> None:
    source = Path("scripts/run_stage43_safety_test.py").read_text(encoding="utf-8")
    assert 'parser.add_argument("--max-parallel", type=int, default=2)' in source
    assert '"--resume"' in source
    assert "ThreadPoolExecutor(max_workers=args.max_parallel)" in source
    assert '("aggregate_metrics.json", "paired_episode_metrics.csv")' in source


def test_safety_freeze_is_bound_to_selected_architecture() -> None:
    source = Path("scripts/freeze_stage43_safety.py").read_text(encoding="utf-8")
    assert "retain two distinct safety intervention types" in source
    assert "primary safety candidate must use the frozen Stage 4.1 architecture" in source
    assert '"architecture_freeze_sha256": _sha256(architecture_marker)' in source
