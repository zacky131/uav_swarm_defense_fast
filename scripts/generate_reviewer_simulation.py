"""Render same-scenario frozen-policy samples for a reviewer video.

The default command creates one clip for each of the six Rev12 methods.  All
clips use training seed 0 and exactly the same simulator seed.  If no scenario
seed is supplied, the seed is selected *before trajectory replay* from the
archived common-test scalar outcomes: it minimizes the sum of absolute
deviations from each selected policy's own common-test mean.

This is a qualitative visualization, not another evaluation and not evidence
of population-level performance.  Aggregate results remain in the manuscript.

Example
-------
Run from the repository root::

    python scripts/generate_reviewer_simulation.py

The generated clips have identical dimensions, frame rate, and simulation
speed, so they can be concatenated by an external video editor.  GIF is the
default because it works with the project's existing ``video`` dependency.
MP4 output requires an ImageIO FFmpeg backend.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter

ROOT = Path(__file__).resolve().parents[1]
ENVIRONMENT_CONFIG = ROOT / "configs/stage2/fixed_team_multi_wave.yaml"
CHECKPOINT_REGISTRY = ROOT / "paper/reproducibility/checkpoint_hashes/rev10_selected.json"


@dataclass(frozen=True)
class Method:
    """One frozen policy and its reviewer-facing label."""

    key: str
    label: str
    checkpoint_pattern: str
    common_metrics_pattern: str
    relation_note: str

    def checkpoint(self, training_seed: int) -> Path:
        return ROOT / self.checkpoint_pattern.format(seed=training_seed)

    def common_metrics(self, training_seed: int) -> Path:
        return ROOT / self.common_metrics_pattern.format(seed=training_seed)


METHODS: dict[str, Method] = {
    "nearest_k1": Method(
        "nearest_k1",
        "Nearest k=1 (DRG-MARL)",
        "runs/kbs_topk_k1_final_seed{seed}/checkpoints/best_mission.pt",
        "outputs/kbs_final_strengthening/topk_common/k1_seed{seed}/episode_metrics.csv",
        "Nearest DD=1 and AD=1 retained",
    ),
    "original_k2": Method(
        "original_k2",
        "Original nearest k=2",
        "runs/stage3_relation_distance_final_seed{seed}/checkpoints/best_mission.pt",
        "outputs/kbs_final_strengthening/topk_common/k2_seed{seed}/episode_metrics.csv",
        "Nearest DD=2 and AD=2 retained",
    ),
    "filtered_mlp_k1": Method(
        "filtered_mlp_k1",
        "Filtered MLP k=1",
        "runs/rev10_filtered_mlp_k1_final_seed{seed}/checkpoints/best_mission.pt",
        "outputs/kbs_rev10/common/filtered_mlp_k1_seed{seed}/episode_metrics.csv",
        "Same nearest selected inputs; no graph messages",
    ),
    "reachability_matched_k1": Method(
        "reachability_matched_k1",
        "Matched analytical prior k=1",
        "runs/rev10_reachability_matched_k1_final_seed{seed}/checkpoints/best_mission.pt",
        "outputs/kbs_rev10/common/reachability_matched_k1_seed{seed}/episode_metrics.csv",
        "Nearest DD=1; analytical-prior AD=1",
    ),
    "random_k1": Method(
        "random_k1",
        "Random relation k=1",
        "runs/kbs_random_k1_final_seed{seed}/checkpoints/best_mission.pt",
        "outputs/kbs_final_mechanism_ablations/common/random_k1_seed{seed}/episode_metrics.csv",
        "Deterministic pseudo-random DD=1 and AD=1",
    ),
    "shared_k1": Method(
        "shared_k1",
        "Shared-message k=1",
        "runs/kbs_untyped_k1_final_seed{seed}/checkpoints/best_mission.pt",
        "outputs/kbs_final_mechanism_ablations/common/untyped_k1_seed{seed}/episode_metrics.csv",
        "Nearest DD=1 and AD=1; shared message map",
    ),
}
DEFAULT_METHODS = tuple(METHODS)


def sha256(path: Path) -> str:
    """Return the SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_common_outcomes(method: Method, training_seed: int) -> dict[int, float]:
    source = method.common_metrics(training_seed)
    if not source.is_file():
        raise FileNotFoundError(f"missing archived common-test metrics: {source}")
    with source.open(newline="", encoding="utf-8") as stream:
        rows = list(csv.DictReader(stream))
    outcomes = {int(row["episode_seed"]): float(row["interception_rate"]) for row in rows}
    if len(rows) != 100 or len(outcomes) != 100:
        raise RuntimeError(f"expected 100 distinct common-test rows in {source}")
    return outcomes


def select_scenario(
    methods: list[Method], training_seed: int, requested_seed: int | None
) -> dict[str, Any]:
    """Select a scenario using archived scalars, before any trajectory is replayed."""
    outcomes = {method.key: _read_common_outcomes(method, training_seed) for method in methods}
    shared = sorted(set.intersection(*(set(values) for values in outcomes.values())))
    if len(shared) != 100:
        raise RuntimeError("selected methods do not share exactly 100 common-test seeds")
    means = {key: float(np.mean(list(values.values()))) for key, values in outcomes.items()}
    if requested_seed is not None:
        if requested_seed not in shared:
            raise ValueError(f"scenario seed {requested_seed} is not in the common-test manifest")
        selected = requested_seed
        rule = "explicit user-supplied common-test scenario seed"
        score: float | None = None
    else:
        scores = {
            seed: sum(abs(outcomes[method.key][seed] - means[method.key]) for method in methods)
            for seed in shared
        }
        selected = min(shared, key=lambda seed: (scores[seed], seed))
        score = float(scores[selected])
        rule = (
            "minimum summed absolute deviation from each selected training-seed "
            "policy's 100-scenario common-test mean; lowest seed breaks ties"
        )
    return {
        "scenario_seed": selected,
        "scenario_index": shared.index(selected),
        "selection_rule": rule,
        "representativeness_score": score,
        "training_seed": training_seed,
        "common_test_means": means,
        "selected_scenario_outcomes": {
            method.key: outcomes[method.key][selected] for method in methods
        },
        "trajectory_inspected_before_selection": False,
    }


def verify_checkpoint(method: Method, training_seed: int) -> tuple[Path, str]:
    """Require the checkpoint and its frozen Rev12 registry digest to agree."""
    checkpoint = method.checkpoint(training_seed)
    if not checkpoint.is_file():
        raise FileNotFoundError(f"missing checkpoint: {checkpoint}")
    registry = json.loads(CHECKPOINT_REGISTRY.read_text(encoding="utf-8"))
    matching = [
        row
        for row in registry["checkpoints"]
        if row["method"] == method.key and int(row["seed"]) == training_seed
    ]
    if len(matching) != 1:
        raise RuntimeError(
            f"expected one frozen registry row for {method.key} seed {training_seed}"
        )
    relative = checkpoint.relative_to(ROOT).as_posix()
    record = matching[0]
    if record["path"] != relative:
        raise RuntimeError(f"registry path mismatch for {method.key}: {record['path']}")
    observed = sha256(checkpoint)
    if observed != record["sha256"]:
        raise RuntimeError(f"checkpoint digest mismatch: {checkpoint}")
    return checkpoint, observed


def selected_relations(actor: Any, flat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Reconstruct exactly the DD/AD records retained at the actor input."""
    encoder = getattr(actor, "encoder", None)
    required = ("max_defenders", "max_attackers", "feature_spec")
    if encoder is None or any(not hasattr(encoder, name) for name in required):
        raise TypeError("reviewer visualization requires a structured selected-input actor")
    observations = torch.from_numpy(flat)
    structured = structured_actor_batch_from_flat(
        observations, encoder.max_defenders, encoder.max_attackers
    )
    if hasattr(encoder, "relation"):
        relation = encoder.relation
        top_k = encoder.top_k
        selection_seed = encoder.selection_seed
    else:
        # FilteredMLPActorEncoder uses this exact selector in selected_input().
        relation = "relation_distance"
        top_k = 1
        selection_seed = 0
    graph = build_local_actor_graph(
        structured,
        encoder.feature_spec,
        relation,
        top_k,
        selection_seed,
    )
    return (
        graph.dd_edge_mask.detach().cpu().numpy().astype(bool),
        graph.da_edge_mask.detach().cpu().numpy().astype(bool),
    )


def _line_history(
    axis: Any,
    history: list[np.ndarray],
    mask_history: list[np.ndarray] | None,
    color: str,
    linewidth: float,
    alpha: float,
) -> None:
    if not history:
        return
    values = np.asarray(history)
    for entity in range(values.shape[1]):
        if mask_history is None:
            valid = np.ones(values.shape[0], dtype=bool)
        else:
            valid = np.asarray(mask_history, dtype=bool)[:, entity]
        if np.count_nonzero(valid) > 1:
            axis.plot(
                values[valid, entity, 0],
                values[valid, entity, 1],
                color=color,
                linewidth=linewidth,
                alpha=alpha,
                zorder=1,
            )


def render_frame(
    figure: Any,
    method: Method,
    env: UAVSwarmDefenseParallelEnv,
    training_seed: int,
    scenario_seed: int,
    dd_edges: np.ndarray,
    ad_edges: np.ndarray,
    defender_history: list[np.ndarray],
    attacker_history: list[np.ndarray],
    spawned_history: list[np.ndarray],
    speed_multiplier: float,
    final: bool,
) -> np.ndarray:
    """Render a 16:9 frame with trajectories, retained inputs, and live outcomes."""
    state = env._state
    config = env.config
    figure.clear()
    grid = figure.add_gridspec(1, 2, width_ratios=(3.25, 1.0), wspace=0.05)
    axis = figure.add_subplot(grid[0, 0])
    info = figure.add_subplot(grid[0, 1])
    info.axis("off")

    axis.axvspan(
        config.arena.x_min,
        config.arena.defense_line_x,
        color="#f0f0f0",
        alpha=0.85,
        zorder=0,
    )
    axis.axvline(
        config.arena.defense_line_x,
        color="#202020",
        linewidth=2.2,
        label="protected boundary",
        zorder=2,
    )
    _line_history(axis, defender_history, None, "#2166ac", 1.1, 0.42)
    _line_history(axis, attacker_history, spawned_history, "#b2182b", 0.9, 0.28)

    defenders = state.defenders
    attackers = state.attackers
    defender_active = defenders.active_mask.astype(bool)
    attacker_active = attackers.active_mask.astype(bool)
    attacker_intercepted = attackers.intercepted_mask.astype(bool)
    attacker_penetrated = attackers.penetrated_mask.astype(bool)

    for ego, source in np.argwhere(dd_edges):
        if defender_active[ego] and defender_active[source]:
            axis.plot(
                [defenders.positions[ego, 0], defenders.positions[source, 0]],
                [defenders.positions[ego, 1], defenders.positions[source, 1]],
                color="#1b9e77",
                linewidth=1.0,
                alpha=0.56,
                zorder=2,
            )
    for ego, source in np.argwhere(ad_edges):
        if defender_active[ego] and attacker_active[source]:
            axis.plot(
                [defenders.positions[ego, 0], attackers.positions[source, 0]],
                [defenders.positions[ego, 1], attackers.positions[source, 1]],
                color="#e6ab02",
                linewidth=1.0,
                alpha=0.62,
                zorder=2,
            )

    axis.scatter(
        defenders.positions[defender_active, 0],
        defenders.positions[defender_active, 1],
        s=58,
        c="#2166ac",
        edgecolors="white",
        linewidths=0.7,
        marker="o",
        label="active defender",
        zorder=5,
    )
    axis.quiver(
        defenders.positions[defender_active, 0],
        defenders.positions[defender_active, 1],
        np.cos(defenders.headings[defender_active]),
        np.sin(defenders.headings[defender_active]),
        color="#08306b",
        scale=13,
        width=0.004,
        zorder=6,
    )
    axis.scatter(
        attackers.positions[attacker_active, 0],
        attackers.positions[attacker_active, 1],
        s=48,
        c="#d73027",
        marker="^",
        edgecolors="white",
        linewidths=0.5,
        label="active attacker",
        zorder=5,
    )
    if np.any(attacker_intercepted):
        axis.scatter(
            attackers.positions[attacker_intercepted, 0],
            attackers.positions[attacker_intercepted, 1],
            s=38,
            c="#4d4d4d",
            marker="x",
            linewidths=1.3,
            label="intercepted",
            zorder=4,
        )
    if np.any(attacker_penetrated):
        axis.scatter(
            attackers.positions[attacker_penetrated, 0],
            attackers.positions[attacker_penetrated, 1],
            s=42,
            c="#762a83",
            marker="P",
            label="penetrated",
            zorder=4,
        )
    for index in np.flatnonzero(defender_active):
        axis.annotate(
            f"D{index}",
            defenders.positions[index],
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            color="#08306b",
        )

    axis.set_xlim(config.arena.x_min, config.arena.x_max)
    axis.set_ylim(config.arena.y_min, config.arena.y_max)
    axis.set_aspect("equal", adjustable="box")
    axis.set_xlabel("x position")
    axis.set_ylabel("y position")
    axis.grid(alpha=0.16)
    axis.set_title(method.label, fontsize=15, fontweight="bold", loc="left")
    handles, labels = axis.get_legend_handles_labels()
    unique = dict(zip(labels, handles, strict=True))
    axis.legend(
        unique.values(),
        unique.keys(),
        loc="upper right",
        fontsize=7,
        framealpha=0.92,
        ncol=2,
    )

    spawned = int(np.count_nonzero(attackers.spawned_mask))
    active_attackers = int(np.count_nonzero(attacker_active))
    status = "EPISODE COMPLETE" if final else "FROZEN-POLICY REPLAY"
    info.text(
        0.0,
        0.98,
        status,
        fontsize=11,
        fontweight="bold",
        color="#333333",
        verticalalignment="top",
    )
    info.text(
        0.0,
        0.89,
        method.relation_note,
        fontsize=8.5,
        wrap=True,
        verticalalignment="top",
    )
    info.text(
        0.0,
        0.75,
        f"Training seed     {training_seed}\n"
        f"Scenario seed     {scenario_seed}\n"
        f"Simulation time   {state.simulation_time:5.1f} s\n"
        f"Playback speed    {speed_multiplier:4.1f}x",
        fontsize=9,
        family="monospace",
        linespacing=1.5,
        verticalalignment="top",
    )
    info.text(
        0.0,
        0.51,
        "LIVE OUTCOME",
        fontsize=10,
        fontweight="bold",
        verticalalignment="top",
    )
    info.text(
        0.0,
        0.43,
        f"Spawned           {spawned:2d}/{config.attackers.episode_total}\n"
        f"Active attackers  {active_attackers:2d}\n"
        f"Intercepted       {state.total_interceptions:2d}\n"
        f"Penetrated        {state.total_penetrations:2d}",
        fontsize=10,
        family="monospace",
        linespacing=1.55,
        verticalalignment="top",
    )
    info.text(
        0.0,
        0.21,
        "Green: retained defender relation\n"
        "Gold: retained attacker relation\n"
        "Relations are actor inputs, not radio links.",
        fontsize=7.8,
        color="#444444",
        linespacing=1.35,
        verticalalignment="top",
    )
    info.text(
        0.0,
        0.085,
        "Illustrative single scenario.\nAggregate evidence is reported across\nfive training seeds in the article.",
        fontsize=8,
        color="#8c2d04",
        fontweight="bold",
        linespacing=1.25,
        verticalalignment="top",
    )
    figure.canvas.draw()
    return np.asarray(figure.canvas.buffer_rgba(), dtype=np.uint8)[..., :3].copy()


def _writer(path: Path, fps: int) -> Any:
    """Open an ImageIO streaming writer with format-appropriate settings."""
    try:
        import imageio.v2 as imageio
    except ImportError as error:
        raise RuntimeError("install the project's 'video' extra to write clips") from error
    if path.suffix.lower() == ".gif":
        return imageio.get_writer(path, mode="I", duration=1.0 / fps, loop=0)
    try:
        return imageio.get_writer(
            path,
            mode="I",
            fps=fps,
            codec="libx264",
            quality=8,
            pixelformat="yuv420p",
        )
    except Exception as error:
        raise RuntimeError(
            "MP4 output needs an ImageIO FFmpeg backend; use --format gif or install imageio-ffmpeg"
        ) from error


@torch.no_grad()
def render_method(
    method: Method,
    checkpoint: Path,
    checkpoint_digest: str,
    training_seed: int,
    scenario_seed: int,
    output: Path,
    device: torch.device,
    fps: int,
    frame_stride: int,
    width: int,
    height: int,
    trail_seconds: float,
    opening_hold_seconds: float,
    ending_hold_seconds: float,
    show_relations: bool,
) -> dict[str, Any]:
    """Replay one frozen policy and stream a single reviewer clip."""
    environment = load_config(ENVIRONMENT_CONFIG)
    algorithm, payload = restore_algorithm(checkpoint, device, environment, actor_only=True)
    env = UAVSwarmDefenseParallelEnv(environment)
    observations, _ = env.reset(seed=scenario_seed)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    dpi = 100
    figure = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi)
    temporary = output.with_name(f"{output.stem}.partial{output.suffix}")
    writer = _writer(temporary, fps)
    dt = float(environment.simulation.dt)
    speed_multiplier = dt * frame_stride * fps
    trail_steps = max(2, round(trail_seconds / dt))
    defender_history: list[np.ndarray] = []
    attacker_history: list[np.ndarray] = []
    spawned_history: list[np.ndarray] = []
    frames = 0
    last_frame: np.ndarray | None = None
    last_dd = np.zeros((environment.defenders.max_count, environment.defenders.max_count), bool)
    last_ad = np.zeros((environment.defenders.max_count, environment.attackers.max_count), bool)
    try:
        while env.agents:
            state = env._state
            defender_history.append(state.defenders.positions.copy())
            attacker_history.append(state.attackers.positions.copy())
            spawned_history.append(state.attackers.spawned_mask.copy())
            defender_history = defender_history[-trail_steps:]
            attacker_history = attacker_history[-trail_steps:]
            spawned_history = spawned_history[-trail_steps:]

            flat = adapter.flatten_agents(observations, env.possible_agents)
            last_dd, last_ad = selected_relations(algorithm.actor, flat)
            if env.current_step() % frame_stride == 0:
                rendered = render_frame(
                    figure,
                    method,
                    env,
                    training_seed,
                    scenario_seed,
                    last_dd if show_relations else np.zeros_like(last_dd),
                    last_ad if show_relations else np.zeros_like(last_ad),
                    defender_history,
                    attacker_history,
                    spawned_history,
                    speed_multiplier,
                    final=False,
                )
                if frames == 0:
                    for _ in range(round(opening_hold_seconds * fps)):
                        writer.append_data(rendered)
                        frames += 1
                writer.append_data(rendered)
                frames += 1
                last_frame = rendered

            actions = algorithm.actor.deterministic(torch.from_numpy(flat).to(device)).cpu().numpy()
            actions[~env.active_defender_mask()] = 0
            observations, _, _, _, _ = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )

        final_frame = render_frame(
            figure,
            method,
            env,
            training_seed,
            scenario_seed,
            last_dd if show_relations else np.zeros_like(last_dd),
            last_ad if show_relations else np.zeros_like(last_ad),
            defender_history,
            attacker_history,
            spawned_history,
            speed_multiplier,
            final=True,
        )
        writer.append_data(final_frame)
        frames += 1
        for _ in range(round(ending_hold_seconds * fps)):
            writer.append_data(final_frame)
            frames += 1
        last_frame = final_frame
        metrics = env.get_metrics()
        metrics.update(
            {
                "episode_seed": scenario_seed,
                "simulation_steps": env.current_step(),
                "interception_rate": float(metrics["interception_rate"]),
            }
        )
    except BaseException:
        writer.close()
        plt.close(figure)
        env.close()
        if temporary.exists():
            temporary.unlink()
        raise
    writer.close()
    plt.close(figure)
    env.close()
    temporary.replace(output)
    if last_frame is None:
        raise RuntimeError("episode produced no video frame")
    return {
        "method": method.key,
        "label": method.label,
        "clip": output.name,
        "frames": frames,
        "fps": fps,
        "duration_seconds": frames / fps,
        "width": width,
        "height": height,
        "frame_stride": frame_stride,
        "simulation_speed_multiplier": speed_multiplier,
        "opening_hold_frames": round(opening_hold_seconds * fps),
        "ending_hold_frames": round(ending_hold_seconds * fps),
        "relations_visible": show_relations,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_digest,
        "checkpoint_actor_encoder": payload["learning_config"]["actor_encoder"],
        "metrics": metrics,
    }


def _markdown(manifest: dict[str, Any]) -> str:
    selection = manifest["selection"]
    lines = [
        "# Reviewer simulation samples",
        "",
        (
            "These clips replay frozen policies on one identical common-test scenario. "
            "They are qualitative illustrations, not aggregate evidence or new evaluation."
        ),
        "",
        f"- Training seed: `{selection['training_seed']}`",
        f"- Scenario seed: `{selection['scenario_seed']}`",
        f"- Selection rule: {selection['selection_rule']}",
        "- Every checkpoint digest was verified against the frozen Rev12 registry.",
        "- Green/gold lines show retained actor inputs, not communication links.",
        "",
        "| Order | Method | Selected-scenario interception | Clip |",
        "|---:|---|---:|---|",
    ]
    outcomes = selection["selected_scenario_outcomes"]
    for index, clip in enumerate(manifest["clips"], start=1):
        lines.append(
            f"| {index} | {clip['label']} | {outcomes[clip['method']]:.3f} "
            f"| [{clip['clip']}]({clip['clip']}) |"
        )
    lines.extend(
        [
            "",
            "All clips use the same resolution, frame rate, and playback speed and can be "
            "combined in the listed order. Keep the on-frame single-scenario disclaimer in "
            "the final reviewer video.",
        ]
    )
    return "\n".join(lines) + "\n"


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("value must be at least 1")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be nonnegative")
    return parsed


def _parse_args(argv: Iterable[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=tuple(METHODS),
        default=list(DEFAULT_METHODS),
        help="frozen methods to render, in desired final-video order",
    )
    parser.add_argument("--training-seed", type=int, choices=range(5), default=0)
    parser.add_argument(
        "--scenario-seed",
        type=int,
        help="explicit common-test seed; otherwise select objectively from archived outcomes",
    )
    parser.add_argument("--output-dir", default="outputs/reviewer_simulation_samples")
    parser.add_argument("--format", choices=("gif", "mp4"), default="gif")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N")
    parser.add_argument("--fps", type=positive_int, default=15)
    parser.add_argument("--frame-stride", type=positive_int, default=4)
    parser.add_argument("--width", type=positive_int, default=1280)
    parser.add_argument("--height", type=positive_int, default=720)
    parser.add_argument("--trail-seconds", type=nonnegative_float, default=8.0)
    parser.add_argument("--opening-hold-seconds", type=nonnegative_float, default=0.7)
    parser.add_argument("--ending-hold-seconds", type=nonnegative_float, default=1.5)
    parser.add_argument("--hide-relations", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="verify inputs and print the objective scenario plan without replaying",
    )
    args = parser.parse_args(argv)
    if len(set(args.methods)) != len(args.methods):
        parser.error("--methods must not contain duplicates")
    return args


def main(argv: Iterable[str] | None = None) -> int:
    args = _parse_args(argv)
    selected_methods = [METHODS[key] for key in args.methods]
    selection = select_scenario(selected_methods, args.training_seed, args.scenario_seed)
    checkpoints = {
        method.key: verify_checkpoint(method, args.training_seed) for method in selected_methods
    }
    plan = {
        "selection": selection,
        "methods": [method.key for method in selected_methods],
        "checkpoints": {
            key: {
                "path": path.relative_to(ROOT).as_posix(),
                "sha256": digest,
            }
            for key, (path, digest) in checkpoints.items()
        },
    }
    if args.dry_run:
        print(json.dumps(plan, indent=2, allow_nan=False))
        return 0

    output_dir = ROOT / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)
    targets = [output_dir / "manifest.json", output_dir / "README.md"]
    targets += [
        output_dir / f"{index:02d}_{method.key}.{args.format}"
        for index, method in enumerate(selected_methods, start=1)
    ]
    existing = [target for target in targets if target.exists()]
    if existing and not args.overwrite:
        raise FileExistsError(
            "refusing to overwrite existing reviewer output(s): "
            + ", ".join(str(path) for path in existing)
        )
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"requested device {device}, but CUDA is unavailable")

    clips = []
    for index, method in enumerate(selected_methods, start=1):
        target = output_dir / f"{index:02d}_{method.key}.{args.format}"
        print(f"[{index}/{len(selected_methods)}] Rendering {method.label} -> {target}", flush=True)
        checkpoint, digest = checkpoints[method.key]
        clip = render_method(
            method=method,
            checkpoint=checkpoint,
            checkpoint_digest=digest,
            training_seed=args.training_seed,
            scenario_seed=int(selection["scenario_seed"]),
            output=target,
            device=device,
            fps=args.fps,
            frame_stride=args.frame_stride,
            width=args.width,
            height=args.height,
            trail_seconds=args.trail_seconds,
            opening_hold_seconds=args.opening_hold_seconds,
            ending_hold_seconds=args.ending_hold_seconds,
            show_relations=not args.hide_relations,
        )
        clips.append(clip)
        print(
            f"  {clip['frames']} frames, {clip['duration_seconds']:.1f}s; "
            f"interception={clip['metrics']['interception_rate']:.3f}",
            flush=True,
        )

    manifest = {
        "schema_version": "1.0",
        "purpose": "qualitative same-scenario frozen-policy reviewer visualization",
        "scientific_scope": (
            "single illustrative scenario; not aggregate evidence, a new evaluation, "
            "or a causal comparison"
        ),
        "environment_config": ENVIRONMENT_CONFIG.relative_to(ROOT).as_posix(),
        "device": str(device),
        "selection": selection,
        "clips": clips,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(_markdown(manifest), encoding="utf-8")
    print(f"Wrote reviewer-video index: {output_dir / 'README.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
