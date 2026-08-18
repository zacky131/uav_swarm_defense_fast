"""Objectively select, log, and plot the frozen same-scenario comparison."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, TypedDict

import matplotlib.pyplot as plt
import numpy as np
import torch

from scripts.kbs.common import FINAL_ENV, ROOT
from scripts.kbs.final_strengthening_common import sha256
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter

SELECTION_JSON = ROOT / "reports/kbs_qualitative_scenario_selection.json"
SELECTION_REPORT = ROOT / "reports/kbs_qualitative_scenario_selection.md"
CAPTION_REPORT = ROOT / "reports/kbs_same_scenario_figure_caption.md"
TRACE_ROOT = ROOT / "outputs/kbs_final_mechanism_ablations/qualitative"
FIGURE_STEM = ROOT / "paper/figures/kbs_same_scenario_relational_edges"


class QualitativeMethod(TypedDict):
    """Frozen inputs for one qualitative policy."""

    label: str
    checkpoint: Path
    metrics: Path


METHODS: dict[str, QualitativeMethod] = {
    "k1": {
        "label": r"Canonical $k=1$",
        "checkpoint": ROOT / "runs/kbs_topk_k1_final_seed0/checkpoints/best_mission.pt",
        "metrics": ROOT
        / "outputs/kbs_final_strengthening/topk_common/k1_seed0/episode_metrics.csv",
    },
    "k2": {
        "label": r"Canonical $k=2$",
        "checkpoint": ROOT
        / "runs/stage3_relation_distance_final_seed0/checkpoints/best_mission.pt",
        "metrics": ROOT
        / "outputs/kbs_final_strengthening/topk_common/k2_seed0/episode_metrics.csv",
    },
    "all_valid": {
        "label": "All valid",
        "checkpoint": ROOT / "runs/kbs_topk_all_valid_final_seed0/checkpoints/best_mission.pt",
        "metrics": ROOT
        / "outputs/kbs_final_strengthening/topk_common/all_valid_seed0/episode_metrics.csv",
    },
}


def _read_metric_rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def select_scenario() -> dict[str, Any]:
    """Freeze the objective scenario before any trajectory is loaded."""
    if SELECTION_JSON.is_file():
        return json.loads(SELECTION_JSON.read_text(encoding="utf-8"))
    existing_traces = list(TRACE_ROOT.glob("*.json")) if TRACE_ROOT.exists() else []
    if existing_traces:
        raise RuntimeError("trajectory artifacts exist before objective scenario selection")
    outcomes: dict[str, dict[int, float]] = {}
    means: dict[str, float] = {}
    for method, definition in METHODS.items():
        checkpoint = definition["checkpoint"]
        metrics = definition["metrics"]
        if not checkpoint.is_file() or not metrics.is_file():
            raise FileNotFoundError(checkpoint if not checkpoint.is_file() else metrics)
        rows = _read_metric_rows(metrics)
        outcomes[method] = {
            int(row["episode_seed"]): float(row["interception_rate"]) for row in rows
        }
        if len(outcomes[method]) != 100:
            raise RuntimeError(f"expected 100 common-test scenarios for {method}")
        means[method] = float(np.mean(list(outcomes[method].values())))
    shared = sorted(set.intersection(*(set(values) for values in outcomes.values())))
    if len(shared) != 100:
        raise RuntimeError("qualitative methods do not share the exact 100 scenarios")
    scores = {
        seed: sum(abs(outcomes[method][seed] - means[method]) for method in METHODS)
        for seed in shared
    }
    selected = min(shared, key=lambda seed: (scores[seed], seed))
    payload = {
        "checkpoint_rule": "training seed 0 for k1, k2, and all-valid",
        "scenario_rule": (
            "minimum sum of absolute per-method episode deviations from each seed-0 "
            "policy's 100-scenario common-test mean; lowest scenario seed breaks ties"
        ),
        "snapshot_rule": "25%, 50%, and 75% of resolved episode transitions",
        "selected_scenario_seed": selected,
        "selected_scenario_index": shared.index(selected),
        "representativeness_score": scores[selected],
        "method_common_means": means,
        "selected_scenario_outcomes": {method: outcomes[method][selected] for method in METHODS},
        "checkpoints": {
            method: {
                "path": definition["checkpoint"].relative_to(ROOT).as_posix(),
                "sha256": sha256(definition["checkpoint"]),
            }
            for method, definition in METHODS.items()
        },
        "trajectory_artifacts_present_before_selection": False,
    }
    SELECTION_JSON.parent.mkdir(parents=True, exist_ok=True)
    SELECTION_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    lines = [
        "# Objective qualitative scenario selection",
        "",
        "This selection was computed only from pre-existing scalar common-test outcomes before any trajectory trace was loaded or plotted.",
        "",
        f"- Checkpoint rule: {payload['checkpoint_rule']}.",
        f"- Scenario rule: {payload['scenario_rule']}.",
        f"- Selected scenario seed: `{selected}` (manifest index `{payload['selected_scenario_index']}`).",
        f"- Representativeness score: `{scores[selected]:.9f}`.",
        "- Snapshot rule: 25%, 50%, and 75% of resolved episode transitions.",
        "- Trajectory artifacts present before selection: `false`.",
        "",
        "| Method | Seed-0 common mean | Selected-scenario outcome | Checkpoint SHA-256 |",
        "|---|---:|---:|---|",
        *(
            f"| {method} | {means[method]:.9f} | {outcomes[method][selected]:.9f} | "
            f"`{sha256(METHODS[method]['checkpoint'])}` |"
            for method in METHODS
        ),
    ]
    SELECTION_REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return payload


def _selected_edges(actor: Any, flat: np.ndarray) -> tuple[list[list[int]], list[list[int]]]:
    encoder = actor.encoder
    observations = torch.from_numpy(flat)
    structured = structured_actor_batch_from_flat(
        observations, encoder.max_defenders, encoder.max_attackers
    )
    graph = build_local_actor_graph(
        structured,
        encoder.feature_spec,
        encoder.relation,
        encoder.top_k,
        encoder.selection_seed,
    )
    dd = [[int(ego), int(source)] for ego, source in graph.dd_edge_mask.nonzero().tolist()]
    ad = [[int(ego), int(source)] for ego, source in graph.da_edge_mask.nonzero().tolist()]
    return dd, ad


def _snapshot(env: UAVSwarmDefenseParallelEnv, actor: Any, flat: np.ndarray) -> dict[str, Any]:
    state = env._state
    dd, ad = _selected_edges(actor, flat)
    return {
        "step": state.current_step,
        "time": state.simulation_time,
        "defender_positions": state.defenders.positions.tolist(),
        "defender_active": state.defenders.active_mask.tolist(),
        "attacker_positions": state.attackers.positions.tolist(),
        "attacker_spawned": state.attackers.spawned_mask.tolist(),
        "attacker_active": state.attackers.active_mask.tolist(),
        "attacker_intercepted": state.attackers.intercepted_mask.tolist(),
        "attacker_penetrated": state.attackers.penetrated_mask.tolist(),
        "dd_edges": dd,
        "ad_edges": ad,
    }


def log_trajectories(device_name: str) -> dict[str, Any]:
    """Rerun exactly three frozen policies on the selected scenario."""
    selection = select_scenario()
    seed = int(selection["selected_scenario_seed"])
    environment = load_config(ROOT / FINAL_ENV)
    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    TRACE_ROOT.mkdir(parents=True, exist_ok=True)
    summaries = {}
    initial_snapshots = []
    for method, definition in METHODS.items():
        target = TRACE_ROOT / f"{method}.json"
        if target.exists():
            payload = json.loads(target.read_text(encoding="utf-8"))
            if payload.get("scenario_seed") != seed:
                raise RuntimeError(f"refusing incompatible trajectory artifact {target}")
            summaries[method] = payload["metrics"]
            initial_snapshots.append(payload["initial_condition"])
            continue
        algorithm, _ = restore_algorithm(
            definition["checkpoint"], device, environment, actor_only=True
        )
        env = UAVSwarmDefenseParallelEnv(environment)
        observations, _ = env.reset(seed=seed)
        adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
        initial_condition = {
            "defender_positions": env._state.defenders.positions.tolist(),
            "spawn_schedule": [event.to_dict() for event in env._schedule],
        }
        initial_snapshots.append(initial_condition)
        traces = []
        events: list[dict[str, Any]] = []
        previous_intercepted = env._state.attackers.intercepted_mask.copy()
        previous_penetrated = env._state.attackers.penetrated_mask.copy()
        while env.agents:
            flat = adapter.flatten_agents(observations, env.possible_agents)
            traces.append(_snapshot(env, algorithm.actor, flat))
            with torch.no_grad():
                actions = (
                    algorithm.actor.deterministic(torch.from_numpy(flat).to(device)).cpu().numpy()
                )
            actions[~env.active_defender_mask()] = 0
            observations, _, _, _, _ = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            state = env._state
            for event_type, current, previous in (
                ("interception", state.attackers.intercepted_mask, previous_intercepted),
                ("penetration", state.attackers.penetrated_mask, previous_penetrated),
            ):
                for attacker in np.flatnonzero(current & ~previous):
                    events.append(
                        {
                            "type": event_type,
                            "step": state.current_step,
                            "attacker": int(attacker),
                            "position": state.attackers.positions[attacker].tolist(),
                        }
                    )
            previous_intercepted = state.attackers.intercepted_mask.copy()
            previous_penetrated = state.attackers.penetrated_mask.copy()
        metrics = env.get_metrics()
        env.close()
        payload = {
            "method": method,
            "scenario_seed": seed,
            "checkpoint": definition["checkpoint"].relative_to(ROOT).as_posix(),
            "checkpoint_sha256": sha256(definition["checkpoint"]),
            "initial_condition": initial_condition,
            "snapshot_fractions": [0.25, 0.5, 0.75],
            "traces": traces,
            "events": events,
            "metrics": metrics,
        }
        target.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        summaries[method] = metrics
    canonical_initial = json.dumps(initial_snapshots[0], sort_keys=True)
    if any(json.dumps(item, sort_keys=True) != canonical_initial for item in initial_snapshots[1:]):
        raise RuntimeError("same-scenario policies did not receive identical initial conditions")
    return {"scenario_seed": seed, "metrics": summaries}


def _draw_panel(axis: Any, payload: dict[str, Any], fraction: float, environment: Any) -> int:
    traces = payload["traces"]
    index = round(fraction * (len(traces) - 1))
    snapshot = traces[index]
    defender_history = np.asarray([row["defender_positions"] for row in traces[: index + 1]])
    attacker_history = np.asarray([row["attacker_positions"] for row in traces[: index + 1]])
    spawned_history = np.asarray([row["attacker_spawned"] for row in traces[: index + 1]], bool)
    for defender in range(defender_history.shape[1]):
        axis.plot(
            defender_history[:, defender, 0],
            defender_history[:, defender, 1],
            color="#2166ac",
            linewidth=0.8,
            alpha=0.8,
        )
    for attacker in range(attacker_history.shape[1]):
        valid = spawned_history[:, attacker]
        if np.any(valid):
            axis.plot(
                attacker_history[valid, attacker, 0],
                attacker_history[valid, attacker, 1],
                color="#b2182b",
                linewidth=0.7,
                alpha=0.55,
            )
    defenders = np.asarray(snapshot["defender_positions"])
    attackers = np.asarray(snapshot["attacker_positions"])
    defender_active = np.asarray(snapshot["defender_active"], bool)
    attacker_active = np.asarray(snapshot["attacker_active"], bool)
    axis.scatter(
        defenders[defender_active, 0],
        defenders[defender_active, 1],
        s=18,
        color="#2166ac",
        marker="o",
        zorder=4,
    )
    axis.scatter(
        attackers[attacker_active, 0],
        attackers[attacker_active, 1],
        s=16,
        color="#b2182b",
        marker="^",
        zorder=4,
    )
    for ego, source in snapshot["dd_edges"]:
        if defender_active[ego] and defender_active[source]:
            axis.plot(
                *zip(defenders[ego], defenders[source], strict=True),
                color="#1b9e77",
                linewidth=0.6,
                alpha=0.7,
            )
    for ego, source in snapshot["ad_edges"]:
        if defender_active[ego] and attacker_active[source]:
            axis.plot(
                *zip(defenders[ego], attackers[source], strict=True),
                color="#e6ab02",
                linewidth=0.6,
                alpha=0.7,
            )
    for event in payload["events"]:
        if event["step"] <= snapshot["step"]:
            marker = "x" if event["type"] == "interception" else "P"
            color = "#4d4d4d" if event["type"] == "interception" else "#d7301f"
            axis.scatter(*event["position"], marker=marker, color=color, s=24, zorder=5)
    axis.axvline(environment.arena.defense_line_x, color="black", linewidth=1.0)
    axis.set_xlim(environment.arena.x_min, environment.arena.x_max)
    axis.set_ylim(environment.arena.y_min, environment.arena.y_max)
    axis.set_aspect("equal", adjustable="box")
    axis.grid(alpha=0.15)
    axis.set_title(f"{int(fraction * 100)}% (t={snapshot['time']:.1f}s)", fontsize=8)
    return int(snapshot["step"])


def generate_figure() -> dict[str, Any]:
    """Render the fixed 3-by-3 trajectory and retained-edge figure."""
    selection = select_scenario()
    payloads = {}
    for method in METHODS:
        source = TRACE_ROOT / f"{method}.json"
        if not source.is_file():
            raise RuntimeError(f"trajectory logging is incomplete: {source}")
        payloads[method] = json.loads(source.read_text(encoding="utf-8"))
    environment = load_config(ROOT / FINAL_ENV)
    figure, axes = plt.subplots(3, 3, figsize=(10.8, 8.6), sharex=True, sharey=True)
    fractions = (0.25, 0.5, 0.75)
    snapshot_steps: dict[str, list[int]] = {}
    for row, (method, definition) in enumerate(METHODS.items()):
        snapshot_steps[method] = []
        for column, fraction in enumerate(fractions):
            snapshot_steps[method].append(
                _draw_panel(axes[row, column], payloads[method], fraction, environment)
            )
            if column == 0:
                axes[row, column].set_ylabel(f"{definition['label']}\ny")
            if row == 2:
                axes[row, column].set_xlabel("x")
    figure.suptitle(
        f"Same initial condition, common-test scenario {selection['selected_scenario_seed']}",
        fontsize=11,
    )
    figure.text(
        0.5,
        0.015,
        "Blue: defenders; red: attackers; green: retained DD; amber: retained AD; x: interception; P: penetration; black: protected line",
        ha="center",
        fontsize=8,
    )
    figure.tight_layout(rect=(0, 0.04, 1, 0.96))
    FIGURE_STEM.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(FIGURE_STEM.with_suffix(".png"), dpi=300)
    figure.savefig(FIGURE_STEM.with_suffix(".pdf"))
    plt.close(figure)
    outcome_lines = []
    for method, payload in payloads.items():
        metrics = payload["metrics"]
        outcome_lines.append(
            f"- {method}: {int(metrics['interceptions'])} intercepted, "
            f"{int(metrics['penetrations'])} penetrated; snapshot steps {snapshot_steps[method]}."
        )
    caption = [
        "# Same-scenario qualitative figure caption",
        "",
        f"Descriptive same-scenario example for common-test seed `{selection['selected_scenario_seed']}` using the frozen training-seed-0 canonical k=1, canonical k=2, and all-valid checkpoints. The seed was selected before trajectory inspection by minimizing the summed absolute deviation of the three scalar episode outcomes from their respective seed-0 common-test means; ties use the lowest immutable seed. Every policy receives the same initial condition. Blue circles/paths are defenders, red triangles/paths are attackers, black is the protected line, crosses mark interceptions, and P markers mark penetrations. Green segments are retained defender-to-defender (DD) edges and amber segments are retained attacker-to-defender (AD) edges at 25%, 50%, and 75% of each resolved episode. This one episode is descriptive and is not evidence of general causality.",
        "",
        *outcome_lines,
    ]
    CAPTION_REPORT.write_text("\n".join(caption) + "\n", encoding="utf-8")
    return {
        "scenario_seed": selection["selected_scenario_seed"],
        "snapshot_steps": snapshot_steps,
        "png": str(FIGURE_STEM.with_suffix(".png").relative_to(ROOT)),
        "pdf": str(FIGURE_STEM.with_suffix(".pdf").relative_to(ROOT)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("select", "log", "figure", "all"))
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if args.action == "select":
        result = select_scenario()
    elif args.action == "log":
        result = log_trajectories(args.device)
    elif args.action == "figure":
        result = generate_figure()
    else:
        select_scenario()
        log_trajectories(args.device)
        result = generate_figure()
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
