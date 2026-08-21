"""Replay frozen nearest/random k=1 actors and quantify selected-edge behavior."""

from __future__ import annotations

import csv
import json
import math
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scripts.kbs.common import COMMON_TEST_SEEDS, FINAL_ENV, ROOT, load_seeds
from scripts.kbs.final_bank_common import METHODS, TRAINING_SEEDS, require_final_bank_freeze
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.graph_learning.local_edges import build_local_actor_graph
from uav_swarm_defense.graph_learning.local_entities import structured_actor_batch_from_flat
from uav_swarm_defense.learning.device import select_device
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter

OUTPUT_ROOT = ROOT / "outputs/kbs_knowledge_validity"
REPORT_ROOT = ROOT / "reports/kbs_final_completion"
TABLE = ROOT / "paper/tables/kbs_knowledge_validity.tex"
METHOD_SLUGS = ("nearest_k1", "random_k1")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty artifact {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def _rank(selected: int, values: np.ndarray, valid: np.ndarray, *, descending: bool) -> int:
    indexes = np.flatnonzero(valid)
    ordered = indexes[np.argsort(values[indexes])]
    if descending:
        ordered = ordered[::-1]
    position = np.flatnonzero(ordered == selected)
    return int(position[0]) + 1 if position.size else 0


def _complete(directory: Path, expected_seeds: list[int]) -> bool:
    metadata = directory / "metadata.json"
    required = (
        directory / "episode_summary.csv",
        directory / "edge_segments.csv",
        directory / "interception_alignment.csv",
    )
    if not directory.exists():
        return False
    if not metadata.is_file() or not all(path.is_file() for path in required):
        raise RuntimeError(f"refusing incomplete knowledge-validity output {directory}")
    payload = json.loads(metadata.read_text(encoding="utf-8"))
    if payload.get("status") != "complete" or payload.get("episode_seeds") != expected_seeds:
        raise RuntimeError(f"knowledge-validity metadata mismatch in {directory}")
    return True


@torch.no_grad()
def evaluate_one(method_slug: str, training_seed: int, device: torch.device) -> None:
    """Run common-test replays with observational edge logging and no policy changes."""
    method = METHODS[method_slug]
    seeds = load_seeds(COMMON_TEST_SEEDS)
    target = OUTPUT_ROOT / f"{method_slug}_seed{training_seed}"
    if _complete(target, seeds):
        print(f"SKIP complete: {target.name}", flush=True)
        return
    if target.exists():
        raise RuntimeError(f"refusing non-empty or partial directory {target}")
    config = load_config(ROOT / FINAL_ENV)
    algorithm, _ = restore_algorithm(
        method.checkpoint(training_seed), device, config, actor_only=True
    )
    encoder = getattr(algorithm.actor, "encoder", None)
    required = ("relation", "top_k", "selection_seed", "feature_spec")
    if encoder is None or not all(hasattr(encoder, field) for field in required):
        raise TypeError("knowledge-validity analysis requires a frozen relation actor")
    env = UAVSwarmDefenseParallelEnv(config)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    dt = float(config.simulation.dt)
    window_half = math.ceil(0.5 / dt)
    window_one = math.ceil(1.0 / dt)
    episode_rows: list[dict[str, Any]] = []
    segment_rows: list[dict[str, Any]] = []
    interception_rows: list[dict[str, Any]] = []
    for episode_index, episode_seed in enumerate(seeds, start=1):
        observations, _ = env.reset(seed=episode_seed)
        histories: list[deque[int | None]] = [deque(maxlen=window_one) for _ in env.possible_agents]
        previous: list[int | None] = [None] * len(env.possible_agents)
        segment_identity: list[int | None] = [None] * len(env.possible_agents)
        segment_steps = [0] * len(env.possible_agents)
        switches = 0
        defender_control_steps = 0
        selected_steps = 0
        ttp_rank_sum = reach_rank_sum = urgency_rank_sum = 0
        ttp_rank1 = reach_rank1 = urgency_rank1 = 0
        ranked_selections = 0
        step = 0
        while env.agents:
            flat = adapter.flatten_agents(observations, env.possible_agents)
            tensor = torch.from_numpy(flat).to(device)
            structured = structured_actor_batch_from_flat(
                tensor, encoder.max_defenders, encoder.max_attackers
            )
            graph = build_local_actor_graph(
                structured,
                encoder.feature_spec,
                encoder.relation,
                encoder.top_k,
                encoder.selection_seed,
            )
            selected: list[int | None] = []
            active = env.active_defender_mask()
            for defender_index in range(len(env.possible_agents)):
                slots = torch.nonzero(graph.da_edge_mask[defender_index], as_tuple=False).flatten()
                attacker = (
                    int(slots[0].item()) if active[defender_index] and slots.numel() else None
                )
                selected.append(attacker)
                histories[defender_index].append(attacker)
                if not active[defender_index]:
                    if segment_identity[defender_index] is not None:
                        segment_rows.append(
                            {
                                "method": method.label,
                                "training_seed": training_seed,
                                "episode_seed": episode_seed,
                                "defender": defender_index,
                                "attacker": segment_identity[defender_index],
                                "duration_steps": segment_steps[defender_index],
                                "duration_seconds": segment_steps[defender_index] * dt,
                            }
                        )
                    segment_identity[defender_index] = None
                    segment_steps[defender_index] = 0
                    previous[defender_index] = None
                    continue
                defender_control_steps += 1
                if attacker is None:
                    if segment_identity[defender_index] is not None:
                        segment_rows.append(
                            {
                                "method": method.label,
                                "training_seed": training_seed,
                                "episode_seed": episode_seed,
                                "defender": defender_index,
                                "attacker": segment_identity[defender_index],
                                "duration_steps": segment_steps[defender_index],
                                "duration_seconds": segment_steps[defender_index] * dt,
                            }
                        )
                    segment_identity[defender_index] = None
                    segment_steps[defender_index] = 0
                    previous[defender_index] = None
                    continue
                selected_steps += 1
                if previous[defender_index] is not None and previous[defender_index] != attacker:
                    switches += 1
                if segment_identity[defender_index] == attacker:
                    segment_steps[defender_index] += 1
                else:
                    if segment_identity[defender_index] is not None:
                        segment_rows.append(
                            {
                                "method": method.label,
                                "training_seed": training_seed,
                                "episode_seed": episode_seed,
                                "defender": defender_index,
                                "attacker": segment_identity[defender_index],
                                "duration_steps": segment_steps[defender_index],
                                "duration_seconds": segment_steps[defender_index] * dt,
                            }
                        )
                    segment_identity[defender_index] = attacker
                    segment_steps[defender_index] = 1
                previous[defender_index] = attacker
                valid = structured.attacker_mask[defender_index].detach().cpu().numpy().astype(bool)
                features = structured.attacker_features[defender_index].detach().cpu().numpy()
                if valid.any():
                    ttp_rank = _rank(attacker, features[:, 7], valid, descending=False)
                    reach_rank = _rank(attacker, features[:, 9], valid, descending=True)
                    urgency_rank = _rank(attacker, features[:, 8], valid, descending=True)
                    ttp_rank_sum += ttp_rank
                    reach_rank_sum += reach_rank
                    urgency_rank_sum += urgency_rank
                    ttp_rank1 += int(ttp_rank == 1)
                    reach_rank1 += int(reach_rank == 1)
                    urgency_rank1 += int(urgency_rank == 1)
                    ranked_selections += 1
            actions = algorithm.actor.deterministic(tensor).cpu().numpy()
            actions[~active] = 0
            observations, _, _, _, infos = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
            for defender_index, agent in enumerate(env.possible_agents):
                for attacker in infos.get(agent, {}).get("captured_attacker_ids", []):
                    history = list(histories[defender_index])
                    interception_rows.append(
                        {
                            "method": method.label,
                            "training_seed": training_seed,
                            "episode_seed": episode_seed,
                            "step": step,
                            "defender": defender_index,
                            "captured_attacker": int(attacker),
                            "selected_immediately_preceding": int(
                                bool(history) and history[-1] == int(attacker)
                            ),
                            "selected_within_preceding_0_5_s": int(
                                int(attacker) in history[-window_half:]
                            ),
                            "selected_within_preceding_1_0_s": int(
                                int(attacker) in history[-window_one:]
                            ),
                        }
                    )
            step += 1
        for defender_index, attacker in enumerate(segment_identity):
            if attacker is not None:
                segment_rows.append(
                    {
                        "method": method.label,
                        "training_seed": training_seed,
                        "episode_seed": episode_seed,
                        "defender": defender_index,
                        "attacker": attacker,
                        "duration_steps": segment_steps[defender_index],
                        "duration_seconds": segment_steps[defender_index] * dt,
                    }
                )
        episode_rows.append(
            {
                "method": method.label,
                "training_seed": training_seed,
                "episode_seed": episode_seed,
                "episode_steps": step,
                "defender_control_steps": defender_control_steps,
                "selected_attacker_steps": selected_steps,
                "selected_attacker_identity_changes": switches,
                "switches_per_100_defender_control_steps": (
                    100.0 * switches / max(defender_control_steps, 1)
                ),
                "ranked_selected_edges": ranked_selections,
                "mean_time_to_penetration_rank": ttp_rank_sum / max(ranked_selections, 1),
                "mean_reachability_margin_rank": reach_rank_sum / max(ranked_selections, 1),
                "mean_urgency_rank": urgency_rank_sum / max(ranked_selections, 1),
                "time_to_penetration_rank1_fraction": ttp_rank1 / max(ranked_selections, 1),
                "reachability_margin_rank1_fraction": reach_rank1 / max(ranked_selections, 1),
                "urgency_rank1_fraction": urgency_rank1 / max(ranked_selections, 1),
            }
        )
        if episode_index % 10 == 0:
            print(
                f"{method_slug} seed {training_seed}: {episode_index}/{len(seeds)} replays",
                flush=True,
            )
    env.close()
    target.mkdir(parents=True, exist_ok=False)
    _write_csv(target / "episode_summary.csv", episode_rows)
    _write_csv(target / "edge_segments.csv", segment_rows)
    if interception_rows:
        _write_csv(target / "interception_alignment.csv", interception_rows)
    else:
        (target / "interception_alignment.csv").write_text(
            "method,training_seed,episode_seed,step,defender,captured_attacker,selected_immediately_preceding,selected_within_preceding_0_5_s,selected_within_preceding_1_0_s\n",
            encoding="utf-8",
        )
    (target / "metadata.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "method": method.label,
                "training_seed": training_seed,
                "episode_seeds": seeds,
                "dt_seconds": dt,
                "half_second_window_steps": window_half,
                "one_second_window_steps": window_one,
                "policy_behavior_changed": False,
            },
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )


def summarize() -> None:
    rows: list[dict[str, Any]] = []
    for method_slug in METHOD_SLUGS:
        method = METHODS[method_slug]
        for seed in TRAINING_SEEDS:
            target = OUTPUT_ROOT / f"{method_slug}_seed{seed}"
            episodes = _read_csv(target / "episode_summary.csv")
            segments = _read_csv(target / "edge_segments.csv")
            interceptions = _read_csv(target / "interception_alignment.csv")
            durations = np.asarray([float(row["duration_seconds"]) for row in segments])
            rows.append(
                {
                    "method": method.label,
                    "training_seed": seed,
                    "episodes": len(episodes),
                    "selected_edge_segments": len(segments),
                    "mean_selected_edge_duration_seconds": float(np.mean(durations)),
                    "median_selected_edge_duration_seconds": float(np.median(durations)),
                    "selected_edge_duration_iqr_seconds": float(
                        np.quantile(durations, 0.75) - np.quantile(durations, 0.25)
                    ),
                    "mean_identity_changes_per_episode": float(
                        np.mean(
                            [float(row["selected_attacker_identity_changes"]) for row in episodes]
                        )
                    ),
                    "switches_per_100_defender_control_steps": float(
                        100
                        * sum(float(row["selected_attacker_identity_changes"]) for row in episodes)
                        / max(sum(float(row["defender_control_steps"]) for row in episodes), 1)
                    ),
                    "interception_events": len(interceptions),
                    "immediately_preceding_alignment": float(
                        np.mean(
                            [float(row["selected_immediately_preceding"]) for row in interceptions]
                        )
                    ),
                    "preceding_0_5_s_alignment": float(
                        np.mean(
                            [float(row["selected_within_preceding_0_5_s"]) for row in interceptions]
                        )
                    ),
                    "preceding_1_0_s_alignment": float(
                        np.mean(
                            [float(row["selected_within_preceding_1_0_s"]) for row in interceptions]
                        )
                    ),
                    "time_to_penetration_rank1_fraction": float(
                        np.average(
                            [float(row["time_to_penetration_rank1_fraction"]) for row in episodes],
                            weights=[float(row["ranked_selected_edges"]) for row in episodes],
                        )
                    ),
                    "reachability_margin_rank1_fraction": float(
                        np.average(
                            [float(row["reachability_margin_rank1_fraction"]) for row in episodes],
                            weights=[float(row["ranked_selected_edges"]) for row in episodes],
                        )
                    ),
                    "urgency_rank1_fraction": float(
                        np.average(
                            [float(row["urgency_rank1_fraction"]) for row in episodes],
                            weights=[float(row["ranked_selected_edges"]) for row in episodes],
                        )
                    ),
                }
            )
    _write_csv(REPORT_ROOT / "knowledge_validity.csv", rows)
    aggregates: list[dict[str, Any]] = []
    for method_slug in METHOD_SLUGS:
        label = METHODS[method_slug].label
        selected = [row for row in rows if row["method"] == label]
        aggregates.append(
            {
                "method": label,
                "mean_edge_duration_s": float(
                    np.mean([row["mean_selected_edge_duration_seconds"] for row in selected])
                ),
                "median_edge_duration_s": float(
                    np.median([row["median_selected_edge_duration_seconds"] for row in selected])
                ),
                "switches_per_100_steps": float(
                    np.mean([row["switches_per_100_defender_control_steps"] for row in selected])
                ),
                "immediate_alignment": float(
                    sum(
                        row["interception_events"] * row["immediately_preceding_alignment"]
                        for row in selected
                    )
                    / sum(row["interception_events"] for row in selected)
                ),
                "alignment_0_5_s": float(
                    sum(
                        row["interception_events"] * row["preceding_0_5_s_alignment"]
                        for row in selected
                    )
                    / sum(row["interception_events"] for row in selected)
                ),
                "alignment_1_0_s": float(
                    sum(
                        row["interception_events"] * row["preceding_1_0_s_alignment"]
                        for row in selected
                    )
                    / sum(row["interception_events"] for row in selected)
                ),
                "ttp_rank1_fraction": float(
                    np.mean([row["time_to_penetration_rank1_fraction"] for row in selected])
                ),
                "reachability_rank1_fraction": float(
                    np.mean([row["reachability_margin_rank1_fraction"] for row in selected])
                ),
            }
        )
    lines = [
        "# Knowledge-validity diagnostics",
        "",
        "Frozen actors were replayed on the existing common 100-scenario set. Logging reconstructed",
        "the exact edge masks from actor inputs before each action and did not change policy behavior.",
        "The statistics are descriptive; they are not a new causal training comparison.",
        "",
        "| Method | Mean edge duration (s) | Switches / 100 defender steps | Immediate capture alignment | Within 0.5 s | Within 1.0 s | TTP rank-1 | Reachability rank-1 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregates:
        lines.append(
            f"| {row['method']} | {row['mean_edge_duration_s']:.3f} | "
            f"{row['switches_per_100_steps']:.3f} | {row['immediate_alignment']:.3f} | "
            f"{row['alignment_0_5_s']:.3f} | {row['alignment_1_0_s']:.3f} | "
            f"{row['ttp_rank1_fraction']:.3f} | {row['reachability_rank1_fraction']:.3f} |"
        )
    (REPORT_ROOT / "knowledge_validity.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    latex = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Descriptive validity of selected attacker relations on common-test replays of five frozen checkpoints. Alignment denotes whether the capturing defender had selected the captured attacker.}",
        r"\label{tab:kbs-knowledge-validity}",
        r"\small",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Duration (s) & Switches/100 & Immediate & Within 1 s \\",
        r"\midrule",
    ]
    for row in aggregates:
        latex.append(
            f"{row['method']} & {row['mean_edge_duration_s']:.3f} & "
            f"{row['switches_per_100_steps']:.3f} & {row['immediate_alignment']:.3f} & "
            f"{row['alignment_1_0_s']:.3f} \\\\"
        )
    latex.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    TABLE.parent.mkdir(parents=True, exist_ok=True)
    TABLE.write_text("\n".join(latex), encoding="utf-8")
    print(json.dumps({"seed_rows": len(rows), "method_summaries": aggregates}, indent=2))


def main() -> int:
    require_final_bank_freeze()
    device = select_device("cuda")
    for method_slug in METHOD_SLUGS:
        for seed in TRAINING_SEEDS:
            evaluate_one(method_slug, seed, device)
    summarize()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
