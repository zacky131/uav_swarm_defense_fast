"""Complete the Rev6 learning and frozen-message analyses without training."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import torch
from torch import Tensor

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scripts.kbs.common import COMMON_TEST_SEEDS, FINAL_ENV, ROOT, load_seeds
from scripts.kbs.generate_rev5_training_behavior import (
    EXPECTED_SEEDS,
    History,
    discover_histories,
)
from uav_swarm_defense.config.loader import load_config
from uav_swarm_defense.envs.parallel_env import UAVSwarmDefenseParallelEnv
from uav_swarm_defense.evaluation.checkpoint_evaluator import restore_algorithm
from uav_swarm_defense.learning.observation_adapter import ObservationAdapter
from uav_swarm_defense.networks.encoded_actor import EncodedActor
from uav_swarm_defense.networks.relation_actor import (
    RelationActorDiagnostics,
    RelationActorEncoder,
)

REPORT_DIR = ROOT / "reports/kbs_rev6_completion"
TABLE_DIR = ROOT / "paper/tables"
FIGURE_DIR = ROOT / "paper/figs"
CACHE_DIR = REPORT_DIR / "relational_message_cache"

LEARNING_PER_SEED = REPORT_DIR / "learning_dynamics_per_seed.csv"
LEARNING_SUMMARY = REPORT_DIR / "learning_dynamics_summary.csv"
LEARNING_REPORT = REPORT_DIR / "learning_dynamics.md"
LEARNING_TABLE = TABLE_DIR / "kbs_learning_dynamics.tex"
LEARNING_PER_SEED_TABLE = TABLE_DIR / "kbs_learning_dynamics_per_seed.tex"

MESSAGE_PER_SEED = REPORT_DIR / "relational_message_diagnostics_per_seed.csv"
MESSAGE_SUMMARY = REPORT_DIR / "relational_message_diagnostics_summary.csv"
MESSAGE_REPORT = REPORT_DIR / "relational_message_diagnostics.md"
MESSAGE_FIGURE_PDF = FIGURE_DIR / "kbs_relational_message_diagnostics.pdf"
MESSAGE_FIGURE_PNG = FIGURE_DIR / "kbs_relational_message_diagnostics.png"
MESSAGE_PER_SEED_TABLE = TABLE_DIR / "kbs_relational_message_diagnostics_per_seed.tex"

THRESHOLD = 0.8
RELATION_TYPES = ("dd", "ad")

DIAGNOSTIC_METHODS = {
    "k2": {
        "label": "Nearest k=2",
        "budget": "k=2",
        "run": "stage3_relation_distance_final_seed{seed}",
    },
    "k4": {
        "label": "Nearest k=4",
        "budget": "k=4",
        "run": "kbs_topk_k4_final_seed{seed}",
    },
    "all_valid": {
        "label": "All valid",
        "budget": "all-valid",
        "run": "kbs_topk_all_valid_final_seed{seed}",
    },
}


def sha256(path: Path) -> str:
    """Return a SHA-256 digest for one provenance artifact."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"cannot write empty CSV: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _learning_row(method: str, seed: int, history: History) -> dict[str, Any]:
    steps = np.asarray(history.steps, dtype=float)
    values = np.asarray(history.values, dtype=float)
    observed_span = float(steps[-1] - steps[0])
    if observed_span <= 0.0:
        raise ValueError(f"learning history has no positive observed span: {history.path}")
    auc = float(np.trapezoid(values, steps) / observed_span)
    crossings = steps[values >= THRESHOLD]
    late = values[-3:]
    return {
        "method": method,
        "training_seed": seed,
        "source_log": history.path.as_posix(),
        "source_sha256": history.source_sha256,
        "first_logged_step": int(steps[0]),
        "last_logged_step": int(steps[-1]),
        "logged_checkpoints": len(steps),
        "normalized_validation_auc": auc,
        "t_0_8": int(crossings[0]) if len(crossings) else "NR",
        "threshold_reached": bool(len(crossings)),
        "late_mean": float(np.mean(late)),
        "late_sd": float(np.std(late, ddof=1)),
    }


def _summarize_learning(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    methods = list(dict.fromkeys(str(row["method"]) for row in per_seed))
    for method in methods:
        selected = [row for row in per_seed if row["method"] == method]
        if len(selected) != len(EXPECTED_SEEDS):
            raise ValueError(f"{method} does not have five learning histories")
        auc = np.asarray([float(row["normalized_validation_auc"]) for row in selected])
        late_mean = np.asarray([float(row["late_mean"]) for row in selected])
        late_sd = np.asarray([float(row["late_sd"]) for row in selected])
        reached = [int(row["t_0_8"]) for row in selected if row["threshold_reached"]]
        rows.append(
            {
                "method": method,
                "n_training_seeds": len(selected),
                "auc_mean": float(np.mean(auc)),
                "auc_sample_sd": float(np.std(auc, ddof=1)),
                "threshold_reached_seeds": len(reached),
                "t_0_8_median_reached": float(np.median(reached)) if reached else "NR",
                "t_0_8_min_reached": min(reached) if reached else "NR",
                "t_0_8_max_reached": max(reached) if reached else "NR",
                "late_mean_across_seeds": float(np.mean(late_mean)),
                "late_mean_sample_sd": float(np.std(late_mean, ddof=1)),
                "within_seed_late_sd_mean": float(np.mean(late_sd)),
                "within_seed_late_sd_sample_sd": float(np.std(late_sd, ddof=1)),
            }
        )
    return rows


def _learning_latex(summary: list[dict[str, Any]]) -> str:
    labels = {
        "Flat+M2 matched": "Flat+M2 matched",
        "DeepSets": r"DeepSets \citep{zaheer2017deepsets}",
        "Distance k=2": r"DRG-MARL, $k=2$",
        "Distance k=1": r"DRG-MARL, $k=1$",
        "Distance k=4": r"DRG-MARL, $k=4$",
        "Distance all-valid": "DRG-MARL, all valid",
    }
    lines = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fixed-team validation dynamics from the logged histories. AUC is normalized over the observed 51.2k--500k interval. $T_{0.8}$ is the median first logged threshold crossing among reaching seeds; no crossing is interpolated. Late values use each seed's final three validation checkpoints.}",
        r"\label{tab:learning-dynamics}",
        r"\small",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Normalized AUC & Reached .8 & $T_{0.8}$ (k) & Late mean / within-seed SD \\",
        r"\midrule",
    ]
    for row in summary:
        t_value = row["t_0_8_median_reached"]
        t_display = "NR" if t_value == "NR" else f"{float(t_value) / 1000:.1f}"
        lines.append(
            f"{labels[str(row['method'])]} & "
            f"{float(row['auc_mean']):.3f} ({float(row['auc_sample_sd']):.3f}) & "
            f"{int(row['threshold_reached_seeds'])}/5 & {t_display} & "
            f"{float(row['late_mean_across_seeds']):.3f} ({float(row['late_mean_sample_sd']):.3f}) / "
            f"{float(row['within_seed_late_sd_mean']):.3f} \\\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table*}"))
    return "\n".join(lines) + "\n"


def _learning_per_seed_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Per-seed fixed-team learning dynamics. $T_{0.8}$ is the first observed crossing and NR denotes not reached.}",
        r"\label{tab:supp-learning-dynamics-per-seed}",
        r"\scriptsize",
        r"\begin{tabular}{lrrrr}",
        r"\toprule",
        r"Method & Seed & AUC & $T_{0.8}$ & Late mean (SD) \\",
        r"\midrule",
    ]
    for row in rows:
        threshold = row["t_0_8"]
        threshold_display = "NR" if threshold == "NR" else f"{int(threshold):,}"
        lines.append(
            f"{row['method']} & {row['training_seed']} & "
            f"{float(row['normalized_validation_auc']):.4f} & {threshold_display} & "
            f"{float(row['late_mean']):.4f} ({float(row['late_sd']):.4f}) \\\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}", r"\end{table}"))
    return "\n".join(lines) + "\n"


def generate_learning_dynamics() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Generate learning metrics from validated fixed-team histories only."""
    histories = discover_histories(ROOT)
    per_seed = [
        _learning_row(method, seed, histories[method][seed])
        for method in histories
        for seed in EXPECTED_SEEDS
    ]
    summary = _summarize_learning(per_seed)
    _write_csv(LEARNING_PER_SEED, per_seed)
    _write_csv(LEARNING_SUMMARY, summary)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    LEARNING_TABLE.write_text(_learning_latex(summary), encoding="utf-8")
    LEARNING_PER_SEED_TABLE.write_text(_learning_per_seed_latex(per_seed), encoding="utf-8")
    report = [
        "# Revision 6 learning dynamics",
        "",
        "The source consists exclusively of deterministic 50-scenario fixed-team validation rows from each final-phase `evaluation_metrics.csv`. The observed interval begins at 51,200 transitions and ends at 500,000; no origin value is invented and no curve is extrapolated, interpolated, or smoothed. Training seed is the replicate.",
        "",
        "Normalized AUC is the trapezoidal area divided by the observed transition span. `T_0.8` is the first logged checkpoint at or above 0.8 and is `NR` otherwise. Late stability uses the final three logged validation values within each seed; the summary then reports seed-level quantities across seeds 0--4.",
        "",
        "| Method | AUC mean (SD) | Reached 0.8 | Median T_0.8 among reached | Late mean (seed SD) | Mean within-seed late SD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        t_value = row["t_0_8_median_reached"]
        t_display = "NR" if t_value == "NR" else f"{int(float(t_value)):,}"
        report.append(
            f"| {row['method']} | {float(row['auc_mean']):.4f} ({float(row['auc_sample_sd']):.4f}) | "
            f"{row['threshold_reached_seeds']}/5 | {t_display} | "
            f"{float(row['late_mean_across_seeds']):.4f} ({float(row['late_mean_sample_sd']):.4f}) | "
            f"{float(row['within_seed_late_sd_mean']):.4f} |"
        )
    report.extend(
        (
            "",
            "The table adds a compact quantitative summary beyond the plotted trajectories and is therefore retained in the main manuscript. A low `T_0.8` after transfer describes entry into the fixed-team phase from a selected bridge checkpoint; it is not interpreted as speed from random initialization.",
        )
    )
    LEARNING_REPORT.write_text("\n".join(report) + "\n", encoding="utf-8")
    return per_seed, summary


def pairwise_cosine_disagreement(messages: Tensor) -> float | None:
    """Return mean unordered-pair cosine disagreement, undefined below two messages."""
    if messages.shape[0] < 2:
        return None
    normalized = messages / torch.linalg.vector_norm(messages, dim=-1, keepdim=True).clamp_min(1e-8)
    cosine = normalized @ normalized.transpose(0, 1)
    pairs = torch.triu_indices(messages.shape[0], messages.shape[0], offset=1)
    return float((1.0 - cosine[pairs[0], pairs[1]]).mean().item())


def _relation_observation(
    diagnostics: RelationActorDiagnostics,
    relation: str,
    active: np.ndarray,
) -> dict[str, list[float]]:
    messages = diagnostics.dd_messages if relation == "dd" else diagnostics.da_messages
    mask = diagnostics.dd_mask if relation == "dd" else diagnostics.da_mask
    distances = diagnostics.dd_distances if relation == "dd" else diagnostics.da_distances
    result: dict[str, list[float]] = defaultdict(list)
    for batch_index in np.flatnonzero(active):
        selected_mask = mask[batch_index]
        selected = messages[batch_index][selected_mask]
        selected_distances = distances[batch_index][selected_mask]
        disagreement = pairwise_cosine_disagreement(selected)
        if disagreement is None:
            continue
        result["pairwise_disagreement"].append(disagreement)
        norms = torch.linalg.vector_norm(selected, dim=-1)
        nearest_index = int(torch.argmin(selected_distances).item())
        nearest = selected[nearest_index]
        additional = torch.cat((selected[:nearest_index], selected[nearest_index + 1 :]), dim=0)
        nearest_norm = torch.linalg.vector_norm(nearest).clamp_min(1e-8)
        additional_norm = torch.linalg.vector_norm(additional, dim=-1).clamp_min(1e-8)
        cosine = (additional @ nearest) / (additional_norm * nearest_norm)
        result["additional_cosine"].append(float(cosine.mean().item()))
        result["nearest_concentration"].append(
            float((norms[nearest_index] / norms.sum().clamp_min(1e-8)).item())
        )
    return result


def _describe(values: list[float], prefix: str) -> dict[str, Any]:
    array = np.asarray(values, dtype=float)
    if not len(array):
        raise ValueError(f"no diagnostic values collected for {prefix}")
    return {
        f"{prefix}_n": len(array),
        f"{prefix}_mean": float(np.mean(array)),
        f"{prefix}_sd": float(np.std(array, ddof=1)) if len(array) > 1 else 0.0,
        f"{prefix}_q25": float(np.percentile(array, 25)),
        f"{prefix}_median": float(np.median(array)),
        f"{prefix}_q75": float(np.percentile(array, 75)),
    }


def _checkpoint(method: str, seed: int) -> Path:
    run = str(DIAGNOSTIC_METHODS[method]["run"]).format(seed=seed)
    return ROOT / "runs" / run / "checkpoints/best_mission.pt"


def _cache_path(method: str, seed: int) -> Path:
    return CACHE_DIR / f"{method}_seed{seed}.json"


def _read_cache(method: str, seed: int, checkpoint_hash: str, manifest_hash: str):
    path = _cache_path(method, seed)
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("checkpoint_sha256") != checkpoint_hash:
        raise RuntimeError(f"cached diagnostic checkpoint mismatch: {path}")
    if payload.get("scenario_manifest_sha256") != manifest_hash:
        raise RuntimeError(f"cached diagnostic scenario manifest mismatch: {path}")
    return payload


@torch.no_grad()
def _evaluate_message_seed(method: str, seed: int, device: torch.device) -> dict[str, Any]:
    checkpoint = _checkpoint(method, seed)
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    checkpoint_hash = sha256(checkpoint)
    manifest_path = ROOT / COMMON_TEST_SEEDS
    manifest_hash = sha256(manifest_path)
    cached = _read_cache(method, seed, checkpoint_hash, manifest_hash)
    if cached is not None:
        print(f"SKIP complete message diagnostic: {method} seed {seed}", flush=True)
        return cached

    seeds = load_seeds(COMMON_TEST_SEEDS)
    if len(seeds) != 100 or len(set(seeds)) != 100:
        raise RuntimeError("common-test diagnostic requires 100 unique scenarios")
    environment = load_config(ROOT / FINAL_ENV)
    algorithm, checkpoint_payload = restore_algorithm(
        checkpoint, device, environment, actor_only=True
    )
    actor = algorithm.actor
    if not isinstance(actor, EncodedActor) or not isinstance(actor.encoder, RelationActorEncoder):
        raise TypeError(f"message diagnostic requires a relation actor: {checkpoint}")
    if checkpoint_payload["learning_config"]["actor_encoder"] not in {
        "relation_distance",
        "relation_full",
    }:
        raise ValueError(f"unexpected relation actor for diagnostic: {checkpoint}")

    env = UAVSwarmDefenseParallelEnv(environment)
    adapter = ObservationAdapter(env.observation_space(env.possible_agents[0]))
    values: dict[str, list[float]] = defaultdict(list)
    agent_steps = 0
    maximum_action_difference = 0.0
    for episode_index, scenario_seed in enumerate(seeds, start=1):
        observations, _ = env.reset(seed=scenario_seed)
        first_step = True
        while env.agents:
            active = env.active_defender_mask()
            flat = adapter.flatten_agents(observations, env.possible_agents)
            tensor = torch.from_numpy(flat).to(device)
            encoded, diagnostics = actor.encoder.forward_with_diagnostics(tensor)
            logged_actions = torch.tanh(actor.mean_network(encoded))
            if first_step:
                ordinary_actions = actor.deterministic(tensor)
                difference = float(torch.max(torch.abs(logged_actions - ordinary_actions)).item())
                maximum_action_difference = max(maximum_action_difference, difference)
                if not torch.equal(logged_actions, ordinary_actions):
                    raise RuntimeError(
                        f"message logging changed deterministic actions by {difference:.3e}"
                    )
                first_step = False
            nearest_encoded, _ = actor.encoder.forward_with_diagnostics(tensor, top_k_override=1)
            nearest_actions = torch.tanh(actor.mean_network(nearest_encoded))
            action_delta = torch.linalg.vector_norm(logged_actions - nearest_actions, dim=-1)
            values["action_sensitivity"].extend(
                float(value) for value in action_delta[torch.from_numpy(active).to(device)].tolist()
            )
            agent_steps += int(np.sum(active))
            for relation in RELATION_TYPES:
                observed = _relation_observation(diagnostics, relation, active)
                for metric, samples in observed.items():
                    values[f"{relation}_{metric}"].extend(samples)
            actions = logged_actions.cpu().numpy()
            actions[~active] = 0.0
            observations, _, _, _, _ = env.step(
                {
                    agent: actions[index].astype(np.float32)
                    for index, agent in enumerate(env.possible_agents)
                }
            )
        if episode_index % 10 == 0:
            print(
                f"Message diagnostic {method} seed {seed}: {episode_index}/{len(seeds)}",
                flush=True,
            )
    env.close()

    definition = DIAGNOSTIC_METHODS[method]
    row: dict[str, Any] = {
        "method": definition["label"],
        "budget": definition["budget"],
        "training_seed": seed,
        "checkpoint": checkpoint.relative_to(ROOT).as_posix(),
        "checkpoint_sha256": checkpoint_hash,
        "scenario_manifest": COMMON_TEST_SEEDS.as_posix(),
        "scenario_manifest_sha256": manifest_hash,
        "scenarios": len(seeds),
        "active_agent_steps": agent_steps,
        "logging_max_abs_action_difference": maximum_action_difference,
    }
    row.update(_describe(values["action_sensitivity"], "action_sensitivity"))
    for relation in RELATION_TYPES:
        disagreement = values[f"{relation}_pairwise_disagreement"]
        row[f"{relation}_pairwise_defined_fraction"] = len(disagreement) / agent_steps
        row.update(_describe(disagreement, f"{relation}_pairwise_disagreement"))
        row.update(
            _describe(values[f"{relation}_additional_cosine"], f"{relation}_additional_cosine")
        )
        row.update(
            _describe(
                values[f"{relation}_nearest_concentration"],
                f"{relation}_nearest_concentration",
            )
        )
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    target = _cache_path(method, seed)
    temporary = target.with_suffix(".tmp")
    temporary.write_text(json.dumps(row, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(target)
    return row


def _summarize_messages(per_seed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for method, definition in DIAGNOSTIC_METHODS.items():
        selected = [row for row in per_seed if row["budget"] == definition["budget"]]
        if len(selected) != len(EXPECTED_SEEDS):
            raise ValueError(f"{method} does not have five message-diagnostic replicates")
        output: dict[str, Any] = {
            "method": definition["label"],
            "budget": definition["budget"],
            "n_training_seeds": len(selected),
            "scenarios_per_seed": 100,
            "logging_max_abs_action_difference": max(
                float(row["logging_max_abs_action_difference"]) for row in selected
            ),
        }
        metrics = [
            "action_sensitivity",
            *[
                f"{relation}_{metric}"
                for relation in RELATION_TYPES
                for metric in (
                    "pairwise_disagreement",
                    "pairwise_defined_fraction",
                    "additional_cosine",
                    "nearest_concentration",
                )
            ],
        ]
        for metric in metrics:
            source = metric if metric.endswith("defined_fraction") else f"{metric}_mean"
            values = np.asarray([float(row[source]) for row in selected])
            output[f"{metric}_mean"] = float(np.mean(values))
            output[f"{metric}_sample_sd"] = float(np.std(values, ddof=1))
        rows.append(output)
    return rows


def _plot_message_diagnostics(per_seed: list[dict[str, Any]]) -> None:
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    # Make the exported manuscript figure independent of any caller's active
    # notebook or interactive Matplotlib style.
    plt.rcdefaults()
    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    figure, axes = plt.subplots(1, 2, figsize=(7.2, 3.1))
    labels = [str(item["budget"]) for item in DIAGNOSTIC_METHODS.values()]
    positions = np.arange(len(labels), dtype=float)
    colors = {"dd": "#4C78A8", "ad": "#F58518"}
    offsets = {"dd": -0.14, "ad": 0.14}
    seed_offsets = np.linspace(-0.045, 0.045, len(EXPECTED_SEEDS))
    for relation in RELATION_TYPES:
        means = []
        deviations = []
        for method_index, definition in enumerate(DIAGNOSTIC_METHODS.values()):
            selected = [row for row in per_seed if row["budget"] == definition["budget"]]
            seed_values = np.asarray(
                [float(row[f"{relation}_pairwise_disagreement_mean"]) for row in selected]
            )
            means.append(float(np.mean(seed_values)))
            deviations.append(float(np.std(seed_values, ddof=1)))
            axes[0].scatter(
                method_index + offsets[relation] + seed_offsets,
                seed_values,
                color=colors[relation],
                s=15,
                alpha=0.75,
                zorder=3,
            )
        axes[0].errorbar(
            positions + offsets[relation],
            means,
            yerr=deviations,
            fmt="D",
            color=colors[relation],
            capsize=3,
            markersize=5,
            linewidth=1.2,
            label=relation.upper(),
            zorder=4,
        )
    action_means = []
    action_deviations = []
    for method_index, definition in enumerate(DIAGNOSTIC_METHODS.values()):
        selected = [row for row in per_seed if row["budget"] == definition["budget"]]
        seed_values = np.asarray([float(row["action_sensitivity_mean"]) for row in selected])
        action_means.append(float(np.mean(seed_values)))
        action_deviations.append(float(np.std(seed_values, ddof=1)))
        axes[1].scatter(
            method_index + seed_offsets,
            seed_values,
            color="#54A24B",
            s=15,
            alpha=0.75,
            zorder=3,
        )
    axes[1].errorbar(
        positions,
        action_means,
        yerr=action_deviations,
        fmt="D",
        color="#2E7D32",
        capsize=3,
        markersize=5,
        linewidth=1.2,
        zorder=4,
    )
    axes[0].set_title("(a) Final-layer message disagreement")
    axes[1].set_title("(b) Action sensitivity to added relations")
    axes[0].set_ylabel("Pairwise cosine disagreement")
    axes[1].set_ylabel(r"$\|u_{\mathrm{full}}-u_{\mathrm{nearest}}\|_2$")
    for axis in axes:
        axis.set_xticks(positions, labels)
        axis.grid(axis="y", alpha=0.24, linewidth=0.6)
    axes[0].set_ylim(bottom=0.0)
    axes[1].set_ylim(bottom=0.0)
    axes[0].legend(frameon=False, loc="best")
    figure.tight_layout(w_pad=1.4)
    figure.savefig(MESSAGE_FIGURE_PDF, bbox_inches="tight")
    figure.savefig(MESSAGE_FIGURE_PNG, dpi=350, bbox_inches="tight")
    plt.close(figure)


def _message_per_seed_latex(rows: list[dict[str, Any]]) -> str:
    lines = [
        r"\begin{table}[h]",
        r"\centering",
        r"\caption{Per-seed frozen relational-message diagnostics on the common 100-scenario test. Values within each seed summarize active agent-steps descriptively.}",
        r"\label{tab:supp-message-diagnostics-per-seed}",
        r"\scriptsize",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llrrrrrr}",
        r"\toprule",
        r"Budget & Seed & DD disagreement & DD defined & AD disagreement & AD defined & $\Delta u$ & Logging $\Delta u_{\max}$ \\",
        r"\midrule",
    ]
    for row in rows:
        lines.append(
            f"{row['budget']} & {row['training_seed']} & "
            f"{float(row['dd_pairwise_disagreement_mean']):.4f} & "
            f"{float(row['dd_pairwise_defined_fraction']):.3f} & "
            f"{float(row['ad_pairwise_disagreement_mean']):.4f} & "
            f"{float(row['ad_pairwise_defined_fraction']):.3f} & "
            f"{float(row['action_sensitivity_mean']):.4f} & "
            f"{float(row['logging_max_abs_action_difference']):.1e} \\\\"
        )
    lines.extend((r"\bottomrule", r"\end{tabular}}", r"\end{table}"))
    return "\n".join(lines) + "\n"


def _message_report(per_seed: list[dict[str, Any]], summary: list[dict[str, Any]]) -> str:
    lines = [
        "# Revision 6 relational message diagnostics",
        "",
        "Frozen training seeds 0--4 for nearest `k=2`, nearest `k=4`, and all-valid are replayed on the identical common 100-scenario manifest. The rollout action is the ordinary deterministic frozen action exposed through the logging path; exact equality with the pre-existing actor call is checked on the first state of every scenario. No counterfactual action is applied to the environment.",
        "",
        "Messages are the typed pre-aggregation vectors from the final message-passing layer. Pairwise cosine disagreement is defined only when at least two messages of that type are retained. Additional-relation cosine compares every non-nearest retained message with the nearest retained message. Action sensitivity compares the frozen actor's ordinary action with the same actor evaluated on the same observation while retaining only the nearest DD and AD relation. These are descriptive representation diagnostics, not causal interference estimates or performance measurements of a newly trained policy.",
        "",
        "| Budget | DD disagreement | DD defined | AD disagreement | AD defined | Action sensitivity | Max logging action difference |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in summary:
        lines.append(
            f"| {row['budget']} | {float(row['dd_pairwise_disagreement_mean']):.4f} "
            f"({float(row['dd_pairwise_disagreement_sample_sd']):.4f}) | "
            f"{float(row['dd_pairwise_defined_fraction_mean']):.3f} | "
            f"{float(row['ad_pairwise_disagreement_mean']):.4f} "
            f"({float(row['ad_pairwise_disagreement_sample_sd']):.4f}) | "
            f"{float(row['ad_pairwise_defined_fraction_mean']):.3f} | "
            f"{float(row['action_sensitivity_mean']):.4f} "
            f"({float(row['action_sensitivity_sample_sd']):.4f}) | "
            f"{float(row['logging_max_abs_action_difference']):.1e} |"
        )
    dd = [float(row["dd_pairwise_disagreement_mean"]) for row in summary]
    ad = [float(row["ad_pairwise_disagreement_mean"]) for row in summary]
    action = [float(row["action_sensitivity_mean"]) for row in summary]
    monotone_disagreement = all(sequence[0] <= sequence[1] <= sequence[2] for sequence in (dd, ad))
    monotone_action = action[0] <= action[1] <= action[2]
    lines.extend(("", "## Interpretation", ""))
    if monotone_disagreement or monotone_action:
        supported = []
        if monotone_disagreement:
            supported.append("pairwise message disagreement")
        if monotone_action:
            supported.append("counterfactual action sensitivity")
        lines.append(
            "Across the three frozen budget conditions, "
            + " and ".join(supported)
            + " increase monotonically. The association is descriptive and does not establish that added relations cause optimization interference or lower mission performance."
        )
    else:
        lines.append(
            "The diagnostics do not identify a simple monotonic representational-disagreement or action-sensitivity mechanism for the non-monotonic budget effect. This negative mechanism result is retained."
        )
    lines.extend(
        (
            "",
            "The per-seed CSV includes defined fractions, medians, interquartile ranges, nearest-message cosine and norm-concentration summaries, exact checkpoint hashes, and the common-test manifest hash. Agent-step observations are used only to construct descriptive within-seed summaries; training seed remains the inferential replicate.",
        )
    )
    return "\n".join(lines) + "\n"


def generate_message_diagnostics(
    device_name: str = "auto",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Evaluate frozen relation actors and export seed-level diagnostics."""
    device = torch.device(
        device_name if device_name != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    per_seed = [
        _evaluate_message_seed(method, seed, device)
        for method in DIAGNOSTIC_METHODS
        for seed in EXPECTED_SEEDS
    ]
    summary = _summarize_messages(per_seed)
    _write_csv(MESSAGE_PER_SEED, per_seed)
    _write_csv(MESSAGE_SUMMARY, summary)
    TABLE_DIR.mkdir(parents=True, exist_ok=True)
    MESSAGE_PER_SEED_TABLE.write_text(_message_per_seed_latex(per_seed), encoding="utf-8")
    _plot_message_diagnostics(per_seed)
    MESSAGE_REPORT.write_text(_message_report(per_seed, summary), encoding="utf-8")
    return per_seed, summary


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--learning-only", action="store_true")
    parser.add_argument("--diagnostics-only", action="store_true")
    args = parser.parse_args()
    if args.learning_only and args.diagnostics_only:
        parser.error("choose at most one of --learning-only and --diagnostics-only")
    payload: dict[str, Any] = {"status": "complete"}
    if not args.diagnostics_only:
        learning_rows, learning_summary = generate_learning_dynamics()
        payload["learning"] = {
            "per_seed_rows": len(learning_rows),
            "methods": len(learning_summary),
            "summary": LEARNING_SUMMARY.relative_to(ROOT).as_posix(),
        }
    if not args.learning_only:
        message_rows, message_summary = generate_message_diagnostics(args.device)
        payload["messages"] = {
            "per_seed_rows": len(message_rows),
            "methods": len(message_summary),
            "summary": MESSAGE_SUMMARY.relative_to(ROOT).as_posix(),
            "figure": MESSAGE_FIGURE_PDF.relative_to(ROOT).as_posix(),
        }
    print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
