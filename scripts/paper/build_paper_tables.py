"""Build traceable LaTeX/CSV paper tables from Stage 3 and its five-seed completion."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import yaml
from common import (
    METHODS,
    PRIMARY_METHODS,
    load_json,
    source_entry,
    tex_escape,
    write_csv,
    write_json,
)

PRIMARY_SOURCE = "outputs/stage3/five_seed_completion/stage3_primary_statistics.json"
OOD_SOURCE = "outputs/stage3/ood_summary.json"
HEURISTIC_SOURCE = "outputs/stage3/sealed_primary/comparison_summary.json"
PHASE1_SOURCE = "outputs/stage3/phase1_development/comparison_summary.json"
MAGAT_CASEC_SOURCE = "reports/magat_casec_comparison/magat_casec_statistics.json"
MAGAT_CASEC_METHODS = {
    "magat_inspired_ppo": "MAGAT-inspired PPO",
    "casec_inspired_sparse_ppo": "CASEC-inspired sparse PPO",
}


def _merge_magat_casec_statistics(primary: dict[str, Any], extension: dict[str, Any]) -> None:
    """Add the two completed baselines to the canonical hierarchical schema."""
    for method_id, display_name in MAGAT_CASEC_METHODS.items():
        result = extension[display_name]
        seed_metrics = result["seed_metrics"]
        for metric, statistics in result["across_training_seeds"].items():
            primary["hierarchical_statistics"].setdefault(metric, {})[method_id] = {
                "training_seed_means": {
                    str(seed): seed_metrics[str(seed)][metric] for seed in range(5)
                },
                "across_training_seeds": statistics,
            }
        primary["training_seed_counts"][method_id] = 5


def _latex_table(
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[Any]],
) -> str:
    columns = "l" + "r" * (len(headers) - 1)
    body = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\small",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        *([r"\resizebox{\textwidth}{!}{%"] if len(headers) > 4 else []),
        rf"\begin{{tabular}}{{{columns}}}",
        r"\toprule",
        " & ".join(tex_escape(header) for header in headers) + r" \\",
        r"\midrule",
    ]
    body.extend(" & ".join(tex_escape(cell) for cell in row) + r" \\" for row in rows)
    body.extend(
        [
            r"\bottomrule",
            r"\end{tabular}",
            *(["}%"] if len(headers) > 4 else []),
            r"\end{table*}",
            "",
        ]
    )
    return "\n".join(body)


def _record(
    manifest: list[dict[str, Any]],
    numbers_rows: list[dict[str, Any]],
    claims: dict[str, Any],
    **kwargs: Any,
) -> None:
    entry = source_entry(**kwargs)
    manifest.append(entry)
    claims[entry["key"]] = entry["value"]
    numbers_rows.append(
        {
            "key": entry["key"],
            "metric": entry["metric"],
            "method": entry["method"],
            "partition": entry["evaluation_partition"],
            "value": entry["value"],
            "source_file": entry["source_file"],
            "source_key": entry["source_column_or_key"],
        }
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-inventory", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--numbers-json", required=True)
    parser.add_argument("--numbers-csv", required=True)
    parser.add_argument("--manifest", required=True)
    args = parser.parse_args()
    if not Path(args.source_inventory).is_file():
        raise FileNotFoundError(args.source_inventory)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    primary = load_json(Path(PRIMARY_SOURCE))
    _merge_magat_casec_statistics(primary, load_json(Path(MAGAT_CASEC_SOURCE)))
    ood = load_json(Path(OOD_SOURCE))
    manifest: list[dict[str, Any]] = []
    number_rows: list[dict[str, Any]] = []
    claims: dict[str, Any] = {}

    environment_path = Path(
        "runs/stage3_relation_distance_final_seed0/resolved_environment_config.yaml"
    )
    environment = yaml.safe_load(environment_path.read_text(encoding="utf-8"))
    environment_rows = [
        ["Defenders", environment["defenders"]["initial_active_count"]],
        [
            "Attacker slots / scheduled",
            f"{environment['attackers']['max_count']} / {environment['attackers']['episode_total']}",
        ],
        ["Waves", len(environment["spawn"]["waves"])],
        ["Observation range", environment["sensor"]["range"]],
        [
            "Communication",
            f"{environment['communication']['mode']}, top-k {environment['communication']['top_k']}",
        ],
        ["Action dimension", 2],
        ["Capture radius", environment["defenders"]["capture_radius"]],
        ["Episode horizon", environment["simulation"]["max_steps"]],
        ["Training/evaluation timestep", environment["simulation"]["dt"]],
        ["Reward components", "intercept, penetration, time, active, energy, collision, boundary"],
        [
            "Collision definition",
            f"defender pair within {2 * environment['defenders']['collision_radius']:.2f} m",
        ],
        ["Boundary definition", "defender outside configured arena"],
    ]
    _write_table_pair(
        output,
        "environment",
        "Stage 3 fixed-team environment and evaluation configuration.",
        "tab:environment",
        ["Item", "Value"],
        environment_rows,
    )
    for item, value in environment_rows:
        _record(
            manifest,
            number_rows,
            claims,
            key=f"environment.{str(item).lower().replace(' ', '_').replace('/', '_')}",
            metric=str(item),
            method="environment",
            training_seed="not applicable",
            partition="configuration",
            source_file=environment_path.as_posix(),
            source_key=str(item),
            aggregation="resolved configuration value",
            generated_artifact="paper/tables/environment.tex",
            value=value,
        )

    method_rows = [
        [
            "Flat IPPO",
            "flat MLP",
            "independent value",
            "none",
            "none",
            64516,
            64385,
            5,
            "500k fixed-team",
        ],
        [
            "M1 MAPPO",
            "flat MLP",
            "agent-conditioned",
            "none",
            "none",
            161796,
            133377,
            5,
            "51.2k diagnostic (post-hoc n=5)",
        ],
        ["M2 MAPPO", "flat MLP", "team value", "none", "none", 64516, 48513, 5, "500k fixed-team"],
        [
            "DeepSets",
            "masked set",
            "team value",
            "set",
            "validity mask",
            29428,
            48513,
            5,
            "200k + 500k",
        ],
        [
            "Distance relation",
            "relation graph",
            "team value",
            "geometry",
            "distance top-k",
            70164,
            48513,
            5,
            "200k + 500k",
        ],
        [
            "Reachability relation",
            "relation graph",
            "team value",
            "reachability",
            "none",
            70420,
            48513,
            5,
            "200k + 500k",
        ],
        [
            "Reachability top-k",
            "relation graph",
            "team value",
            "reachability",
            "top-k",
            70420,
            48513,
            5,
            "200k + 500k",
        ],
        [
            "Flat + graph critic",
            "flat MLP",
            "graph team value",
            "critic only",
            "top-k",
            64516,
            45289,
            5,
            "200k + 500k (post-hoc n=5)",
        ],
        [
            "Graph actor + critic",
            "relation graph",
            "graph team value",
            "reachability",
            "top-k",
            70420,
            45289,
            5,
            "200k + 500k (post-hoc n=5)",
        ],
        [
            "MAGAT-inspired PPO",
            "relation attention",
            "team value",
            "generic typed",
            "learned soft attention",
            65124,
            48513,
            5,
            "200k + 500k (post-hoc baseline)",
        ],
        [
            "CASEC-inspired sparse PPO",
            "relation graph",
            "team value",
            "action-probe variance",
            "learned top-k",
            72902,
            48513,
            5,
            "200k + 500k (post-hoc baseline)",
        ],
        ["Hungarian", "scripted", "none", "assignment", "one-to-one", 0, 0, 0, "not trained"],
        ["Random", "scripted", "none", "none", "none", 0, 0, 0, "not trained"],
    ]
    _write_table_pair(
        output,
        "methods",
        (
            "Compared methods. M1 and graph-critic seeds 3--4 are post-hoc completions; "
            "MAGAT and CASEC are post-hoc inspired baselines."
        ),
        "tab:methods",
        [
            "Method",
            "Actor",
            "Critic",
            "Relation",
            "Pruning",
            "Actor par.",
            "Critic par.",
            "Seeds",
            "Transitions",
        ],
        method_rows,
    )
    for row in method_rows:
        method_source = (
            "reports/magat_casec_baseline_audit.md"
            if row[0] in set(MAGAT_CASEC_METHODS.values())
            else "reports/stage3_performance_benchmark.md"
        )
        for column, value in zip(
            [
                "method",
                "actor",
                "critic",
                "relation",
                "pruning",
                "actor_parameters",
                "critic_parameters",
                "training_seeds",
                "training_transitions",
            ],
            row,
            strict=True,
        ):
            _record(
                manifest,
                number_rows,
                claims,
                key=f"methods.{row[0].lower().replace(' ', '_').replace('+', 'plus')}.{column}",
                metric=column,
                method=str(row[0]),
                training_seed=str(row[7]),
                partition="architecture metadata",
                source_file=method_source,
                source_key=f"Parameter allocation/{row[0]}/{column}",
                aggregation="reported architecture metadata",
                generated_artifact="paper/tables/methods.tex",
                value=value,
            )

    primary_rows = []
    safety_rows = []
    primary_csv = []
    safety_csv = []
    seed_statistics_rows = []
    seed_statistics_csv = []
    for method in PRIMARY_METHODS:
        extension_method = method in MAGAT_CASEC_METHODS
        statistics_source = MAGAT_CASEC_SOURCE if extension_method else PRIMARY_SOURCE
        statistics_prefix = f"{METHODS[method]}/" if extension_method else ""
        evaluation_partition = (
            "frozen common in-distribution test"
            if extension_method
            else "stage3 sealed in-distribution"
        )
        mission_values = {}
        for metric in (
            "interception_rate",
            "penetrations",
            "perfect_defense",
            "deterministic_policy_return",
            "mean_interception_time",
        ):
            method_stats = primary["hierarchical_statistics"][metric][method]
            stats = method_stats["across_training_seeds"]
            mission_values[metric] = stats
            for field in ("mean", "ci95_lower", "ci95_upper"):
                _record(
                    manifest,
                    number_rows,
                    claims,
                    key=f"primary.{method}.{metric}.{field}",
                    metric=metric,
                    method=METHODS[method],
                    training_seed=f"n={int(stats['count'])}",
                    partition=evaluation_partition,
                    source_file=statistics_source,
                    source_key=(
                        f"{statistics_prefix}across_training_seeds/{metric}/{field}"
                        if extension_method
                        else f"hierarchical_statistics/{metric}/{method}/across_training_seeds/{field}"
                    ),
                    aggregation=(
                        "episode mean within training seed; bootstrap across "
                        "training seeds (10,000 resamples; metric seed 300+index)"
                    ),
                    generated_artifact="paper/tables/primary_results.tex",
                    value=stats[field],
                )
            if metric == "interception_rate":
                seed_values = method_stats["training_seed_means"]
                seed_statistics_rows.append(
                    [
                        METHODS[method],
                        int(stats["count"]),
                        *(
                            f"{seed_values[str(seed)]:.3f}" if str(seed) in seed_values else "—"
                            for seed in range(5)
                        ),
                        f"{stats['mean']:.3f}",
                        f"{stats['standard_deviation']:.3f}",
                        f"{stats['median']:.3f}",
                        f"{stats['interquartile_range']:.3f}",
                        f"{stats['ci95_lower']:.3f}",
                        f"{stats['ci95_upper']:.3f}",
                    ]
                )
                seed_statistics_csv.append(
                    {
                        "method": METHODS[method],
                        "training_seeds": int(stats["count"]),
                        **{f"seed_{seed}": seed_values.get(str(seed), "") for seed in range(5)},
                        "mean": stats["mean"],
                        "standard_deviation": stats["standard_deviation"],
                        "median": stats["median"],
                        "interquartile_range": stats["interquartile_range"],
                        "ci95_lower": stats["ci95_lower"],
                        "ci95_upper": stats["ci95_upper"],
                    }
                )
                for field in (
                    "count",
                    "standard_deviation",
                    "median",
                    "interquartile_range",
                ):
                    _record(
                        manifest,
                        number_rows,
                        claims,
                        key=f"primary.{method}.{metric}.{field}",
                        metric=metric,
                        method=METHODS[method],
                        training_seed=f"n={int(stats['count'])}",
                        partition=evaluation_partition,
                        source_file=statistics_source,
                        source_key=(
                            f"{statistics_prefix}across_training_seeds/{metric}/{field}"
                            if extension_method
                            else f"hierarchical_statistics/{metric}/{method}/across_training_seeds/{field}"
                        ),
                        aggregation="training-seed descriptive statistic",
                        generated_artifact="paper/tables/per_seed_statistics.tex",
                        value=stats[field],
                    )
                for seed, value in seed_values.items():
                    _record(
                        manifest,
                        number_rows,
                        claims,
                        key=f"primary.{method}.{metric}.seed_{seed}",
                        metric=metric,
                        method=METHODS[method],
                        training_seed=seed,
                        partition=evaluation_partition,
                        source_file=statistics_source,
                        source_key=(
                            f"{statistics_prefix}seed_metrics/{seed}/{metric}"
                            if extension_method
                            else f"hierarchical_statistics/{metric}/{method}/training_seed_means/{seed}"
                        ),
                        aggregation="mean across 100 sealed scenarios for one trained policy",
                        generated_artifact="paper/tables/per_seed_statistics.tex",
                        value=value,
                    )
        interception = mission_values["interception_rate"]
        _record(
            manifest,
            number_rows,
            claims,
            key=f"primary_table.{method}.training_seed_count",
            metric="training_seed_count",
            method=METHODS[method],
            training_seed=f"n={int(interception['count'])}",
            partition=evaluation_partition,
            source_file=statistics_source,
            source_key=(
                f"{statistics_prefix}across_training_seeds/interception_rate/count"
                if extension_method
                else f"training_seed_counts/{method}"
            ),
            aggregation="number of independently trained policies",
            generated_artifact="paper/tables/primary_results.tex",
            value=int(interception["count"]),
        )
        for field in ("mean", "ci95_lower", "ci95_upper"):
            _record(
                manifest,
                number_rows,
                claims,
                key=f"per_seed_table.{method}.interception_rate.{field}",
                metric="interception_rate",
                method=METHODS[method],
                training_seed=f"n={int(interception['count'])}",
                partition=evaluation_partition,
                source_file=statistics_source,
                source_key=(
                    f"{statistics_prefix}across_training_seeds/interception_rate/{field}"
                    if extension_method
                    else f"hierarchical_statistics/interception_rate/{method}/across_training_seeds/{field}"
                ),
                aggregation="across-training-seed statistic",
                generated_artifact="paper/tables/per_seed_statistics.tex",
                value=interception[field],
            )
        primary_rows.append(
            [
                METHODS[method],
                int(interception["count"]),
                f"{interception['mean']:.3f} [{interception['ci95_lower']:.3f}, {interception['ci95_upper']:.3f}]",
                f"{mission_values['penetrations']['mean']:.2f}",
                f"{mission_values['perfect_defense']['mean']:.3f}",
                f"{mission_values['deterministic_policy_return']['mean']:.2f}",
                f"{mission_values['mean_interception_time']['mean']:.2f}",
            ]
        )
        primary_csv.append(
            {
                "method": METHODS[method],
                "training_seeds": int(interception["count"]),
                "interception_mean": interception["mean"],
                "interception_ci95_lower": interception["ci95_lower"],
                "interception_ci95_upper": interception["ci95_upper"],
                "penetrations": mission_values["penetrations"]["mean"],
                "perfect_defense": mission_values["perfect_defense"]["mean"],
                "return": mission_values["deterministic_policy_return"]["mean"],
                "mean_interception_time": mission_values["mean_interception_time"]["mean"],
            }
        )
        safety_values = {}
        for metric in (
            "unique_collision_events",
            "collision_pair_steps",
            "collision_contact_time_seconds",
            "episodes_with_collision",
            "minimum_defender_defender_separation",
            "boundary_entry_events",
            "boundary_contact_time_seconds",
        ):
            stats = primary["hierarchical_statistics"][metric][method]["across_training_seeds"]
            safety_values[metric] = stats["mean"]
            _record(
                manifest,
                number_rows,
                claims,
                key=f"safety.{method}.{metric}.mean",
                metric=metric,
                method=METHODS[method],
                training_seed=f"n={int(stats['count'])}",
                partition=evaluation_partition,
                source_file=statistics_source,
                source_key=(
                    f"{statistics_prefix}across_training_seeds/{metric}/mean"
                    if extension_method
                    else f"hierarchical_statistics/{metric}/{method}/across_training_seeds/mean"
                ),
                aggregation="mean across training-seed episode means",
                generated_artifact="paper/tables/safety_results.tex",
                value=stats["mean"],
            )
        safety_rows.append(
            [METHODS[method], *(f"{safety_values[key]:.2f}" for key in safety_values)]
        )
        safety_csv.append({"method": METHODS[method], **safety_values})

    heuristics = {
        row["policy"]: row
        for row in json.loads(Path(HEURISTIC_SOURCE).read_text(encoding="utf-8"))
        if row["policy"] in {"assignment_policy", "random"}
    }
    for method in ("assignment_policy", "random"):
        row = heuristics[method]
        stats = row["interception_statistics"]
        values = {
            "interception_rate": stats["mean"],
            "penetrations": row["mean_penetrations"],
            "perfect_defense": row["perfect_defense_rate"],
            "deterministic_policy_return": row["mean_deterministic_policy_return"],
            "mean_interception_time": row["mean_interception_time"],
        }
        primary_rows.append(
            [
                METHODS[method],
                "—",
                f"{stats['mean']:.3f} [{stats['ci95_lower']:.3f}, {stats['ci95_upper']:.3f}]",
                f"{values['penetrations']:.2f}",
                f"{values['perfect_defense']:.3f}",
                f"{values['deterministic_policy_return']:.2f}",
                f"{values['mean_interception_time']:.2f}",
            ]
        )
        primary_csv.append(
            {
                "method": METHODS[method],
                "training_seeds": 0,
                "interception_mean": stats["mean"],
                "interception_ci95_lower": stats["ci95_lower"],
                "interception_ci95_upper": stats["ci95_upper"],
                "penetrations": values["penetrations"],
                "perfect_defense": values["perfect_defense"],
                "return": values["deterministic_policy_return"],
                "mean_interception_time": values["mean_interception_time"],
            }
        )
        for field in ("ci95_lower", "ci95_upper"):
            _record(
                manifest,
                number_rows,
                claims,
                key=f"primary.{method}.interception_rate.{field}",
                metric="interception_rate",
                method=METHODS[method],
                training_seed="scripted heuristic",
                partition="stage3 sealed in-distribution",
                source_file=HEURISTIC_SOURCE,
                source_key=f"policy={method}/interception_statistics/{field}",
                aggregation="bootstrap across 100 sealed scenarios",
                generated_artifact="paper/tables/primary_results.tex",
                value=stats[field],
            )
        _record(
            manifest,
            number_rows,
            claims,
            key=f"primary_table.{method}.training_seed_count",
            metric="training_seed_count",
            method=METHODS[method],
            training_seed="scripted heuristic",
            partition="stage3 sealed in-distribution",
            source_file=HEURISTIC_SOURCE,
            source_key=f"policy={method}/policy",
            aggregation="scripted policy; no training seeds",
            generated_artifact="paper/tables/primary_results.tex",
            value=0,
        )
        for metric, value in values.items():
            source_key = (
                "interception_statistics/mean"
                if metric == "interception_rate"
                else {
                    "penetrations": "mean_penetrations",
                    "perfect_defense": "perfect_defense_rate",
                    "deterministic_policy_return": "mean_deterministic_policy_return",
                    "mean_interception_time": "mean_interception_time",
                }[metric]
            )
            _record(
                manifest,
                number_rows,
                claims,
                key=f"primary.{method}.{metric}.mean",
                metric=metric,
                method=METHODS[method],
                training_seed="scripted heuristic",
                partition="stage3 sealed in-distribution",
                source_file=HEURISTIC_SOURCE,
                source_key=f"policy={method}/{source_key}",
                aggregation="mean across 100 sealed scenarios",
                generated_artifact="paper/tables/primary_results.tex",
                value=value,
            )
        safety_values = {
            "unique_collision_events": row["mean_unique_collision_events"],
            "collision_pair_steps": row["mean_collision_pair_steps"],
            "collision_contact_time_seconds": row["mean_collision_contact_time_seconds"],
            "episodes_with_collision": row["episodes_with_collision_rate"],
            "minimum_defender_defender_separation": row["mean_minimum_defender_separation"],
            "boundary_entry_events": row["mean_boundary_entry_events"],
            "boundary_contact_time_seconds": row["mean_boundary_contact_time_seconds"],
        }
        safety_rows.append(
            [METHODS[method], *(f"{safety_values[key]:.2f}" for key in safety_values)]
        )
        safety_csv.append({"method": METHODS[method], **safety_values})
        for metric, value in safety_values.items():
            source_key = {
                "unique_collision_events": "mean_unique_collision_events",
                "collision_pair_steps": "mean_collision_pair_steps",
                "collision_contact_time_seconds": "mean_collision_contact_time_seconds",
                "episodes_with_collision": "episodes_with_collision_rate",
                "minimum_defender_defender_separation": "mean_minimum_defender_separation",
                "boundary_entry_events": "mean_boundary_entry_events",
                "boundary_contact_time_seconds": "mean_boundary_contact_time_seconds",
            }[metric]
            _record(
                manifest,
                number_rows,
                claims,
                key=f"safety.{method}.{metric}.mean",
                metric=metric,
                method=METHODS[method],
                training_seed="scripted heuristic",
                partition="stage3 sealed in-distribution",
                source_file=HEURISTIC_SOURCE,
                source_key=f"policy={method}/{source_key}",
                aggregation="mean across 100 sealed scenarios",
                generated_artifact="paper/tables/safety_results.tex",
                value=value,
            )
    _write_table_pair(
        output,
        "primary_results",
        (
            "Frozen common-test mission performance after five-seed completion and "
            "post-hoc learned-baseline extension. Intervals use training seed as replicate."
        ),
        "tab:primary",
        [
            "Method",
            "Seeds",
            "Interception [95% CI]",
            "Penetrations",
            "Perfect",
            "Return",
            "Intercept time",
        ],
        primary_rows,
        primary_csv,
    )
    _write_table_pair(
        output,
        "safety_results",
        "Frozen common-test safety exposure. Events, pair-steps, and contact duration are distinct.",
        "tab:safety",
        [
            "Method",
            "Coll. starts",
            "Pair-steps",
            "Contact s",
            "Episodes",
            "Min. sep.",
            "Boundary starts",
            "Boundary s",
        ],
        safety_rows,
        safety_csv,
    )
    _write_table_pair(
        output,
        "per_seed_statistics",
        "Per-training-seed frozen common-test interception and across-seed statistics.",
        "tab:seed-statistics",
        [
            "Method",
            "n",
            "Seed 0",
            "Seed 1",
            "Seed 2",
            "Seed 3",
            "Seed 4",
            "Mean",
            "SD",
            "Median",
            "IQR",
            "CI low",
            "CI high",
        ],
        seed_statistics_rows,
        seed_statistics_csv,
    )

    ood_names = {
        "ood_population_3d8a": "Population 3/8",
        "ood_population_5d16a": "Population 5/16",
        "ood_population_6d24a": "Population 6/24",
        "ood_population_8d40a": "Population 8/40",
        "ood_dynamics": "Dynamics/waves",
        "ood_attacker_strategies": "Split/Apollonius",
        "ood_sector_concentration": "Sector concentration",
        "ood_staggered_decoys_robustness": "Observation robustness",
    }
    ood_rows, ood_csv = [], []
    for config, label in ood_names.items():
        values = {}
        for method in (
            "g2_relation_distance",
            "g5_reachability_topk",
            "f0_ippo_phaseb",
            "assignment_policy",
        ):
            method_value = ood["configurations"][config].get(method)
            if method_value is None or method_value.get("status") == "structurally_unavailable":
                values[method] = "unavailable"
                _record(
                    manifest,
                    number_rows,
                    claims,
                    key=f"ood.{config}.{method}.status",
                    metric="availability",
                    method=METHODS[method],
                    training_seed="not applicable",
                    partition="stage3 OOD test",
                    source_file=OOD_SOURCE,
                    source_key=f"configurations/{config}/{method}/status",
                    aggregation="structural compatibility check",
                    generated_artifact="paper/tables/ood_results.tex",
                    value="structurally_unavailable",
                )
                continue
            if "across_training_seed_statistics" in method_value:
                value = method_value["across_training_seed_statistics"]["interception_rate"]["mean"]
                source_key = f"configurations/{config}/{method}/across_training_seed_statistics/interception_rate/mean"
                aggregation = "mean across five training-seed policy means"
            else:
                value = method_value["scenario_means"]["interception_rate"]
                source_key = f"configurations/{config}/{method}/scenario_means/interception_rate"
                aggregation = "mean across 100 OOD scenarios"
            values[method] = value
            _record(
                manifest,
                number_rows,
                claims,
                key=f"ood.{config}.{method}.interception",
                metric="interception_rate",
                method=METHODS[method],
                training_seed="n=5" if method.startswith(("g2", "g5", "f0")) else "scripted",
                partition="stage3 OOD test",
                source_file=OOD_SOURCE,
                source_key=source_key,
                aggregation=aggregation,
                generated_artifact="paper/tables/ood_results.tex",
                value=value,
            )
        ood_rows.append(
            [
                label,
                *(
                    f"{values[key]:.3f}" if isinstance(values[key], float) else values[key]
                    for key in (
                        "g2_relation_distance",
                        "g5_reachability_topk",
                        "f0_ippo_phaseb",
                        "assignment_policy",
                    )
                ),
            ]
        )
        ood_csv.append({"configuration": label, **values})
    _write_table_pair(
        output,
        "ood_results",
        "Frozen zero-shot performance on the tested OOD configurations.",
        "tab:ood",
        ["Configuration", "Distance", "Reach. top-k", "Flat IPPO", "Hungarian"],
        ood_rows,
        ood_csv,
    )

    runtime_methods = {
        "f0_ippo": ("Flat IPPO", 64516, 64385),
        "s1_deepsets": ("DeepSets", 29428, 48513),
        "g2_relation_distance": ("Distance relation", 70164, 48513),
        "g4_reachability": ("Reachability relation", 70420, 48513),
    }
    runtime_rows, runtime_csv = [], []
    for filename, (label, actor_parameters, critic_parameters) in runtime_methods.items():
        data = load_json(Path(f"outputs/stage3/performance/{filename}.json"))
        cpu = data["devices"]["cpu"]["actor"]
        cuda = data["devices"]["cuda"]["actor"]
        values = {
            "actor_parameters": actor_parameters,
            "critic_parameters": critic_parameters,
            "cpu_b1_us": 1e6 * cpu["1"]["p50_total_batch_latency_seconds"],
            "cpu_b4_us": 1e6 * cpu["4"]["p50_total_batch_latency_seconds"],
            "cuda_b1_us": 1e6 * cuda["1"]["p50_total_batch_latency_seconds"],
            "cuda_b4_us": 1e6 * cuda["4"]["p50_total_batch_latency_seconds"],
            "rollout_steps_s": {
                "Flat IPPO": None,
                "DeepSets": 522.6,
                "Distance relation": 508.6,
                "Reachability relation": 503.4,
            }[label],
            "training_wall_time_hours": {
                "Flat IPPO": None,
                "DeepSets": None,
                "Distance relation": None,
                "Reachability relation": None,
            }[label],
            "gpu_memory_mb": {
                "Flat IPPO": None,
                "DeepSets": 93.7,
                "Distance relation": 181.0,
                "Reachability relation": 181.6,
            }[label],
        }
        runtime_rows.append(
            [
                label,
                actor_parameters,
                critic_parameters,
                f"{values['cpu_b1_us']:.1f}",
                f"{values['cpu_b4_us']:.1f}",
                f"{values['cuda_b1_us']:.1f}",
                f"{values['cuda_b4_us']:.1f}",
                values["rollout_steps_s"] if values["rollout_steps_s"] else "unavailable",
                values["training_wall_time_hours"]
                if values["training_wall_time_hours"]
                else "unavailable",
                values["gpu_memory_mb"] if values["gpu_memory_mb"] else "unavailable",
            ]
        )
        runtime_csv.append({"method": label, **values})
        for metric, value in values.items():
            if value is None:
                continue
            source = (
                f"outputs/stage3/performance/{filename}.json"
                if "us" in metric
                else "reports/stage3_performance_benchmark.md"
            )
            _record(
                manifest,
                number_rows,
                claims,
                key=f"runtime.{filename}.{metric}",
                metric=metric,
                method=label,
                training_seed="representative seed 0" if "us" in metric else "five-seed median",
                partition="synthetic benchmark" if "us" in metric else "training logs",
                source_file=source,
                source_key=metric,
                aggregation="synchronized p50"
                if "us" in metric
                else "median across final training runs",
                generated_artifact="paper/tables/runtime_results.tex",
                value=value,
            )
    _write_table_pair(
        output,
        "runtime_results",
        "Model size and synchronized inference cost. Latencies are total batch microseconds.",
        "tab:runtime",
        [
            "Method",
            "Actor par.",
            "Critic par.",
            "CPU b1",
            "CPU b4",
            "CUDA b1",
            "CUDA b4",
            "Rollout/s",
            "Train h",
            "GPU MB",
        ],
        runtime_rows,
        runtime_csv,
    )

    interception = primary["hierarchical_statistics"]["interception_rate"]
    phase1 = {
        row["policy"]: row for row in json.loads(Path(PHASE1_SOURCE).read_text(encoding="utf-8"))
    }
    ablation_specs = [
        ("Flat MLP", "none", "none", 5, "f0_ippo_phaseb", "primary"),
        ("DeepSets", "set", "mask", 5, "s1_deepsets", "primary"),
        (
            "Full relation",
            "geometry",
            "none",
            1,
            "stage3_p1_relation_full_phaseb_seed0__best_mission",
            "development screen",
        ),
        (
            "Distance relation",
            "geometry",
            "distance top-k",
            5,
            "g2_relation_distance",
            "primary",
        ),
        (
            "Learned attention",
            "attention",
            "mask",
            1,
            "stage3_p1_attention_phaseb_seed0__best_mission",
            "development screen",
        ),
        (
            "Reachability relation",
            "reachability",
            "none",
            5,
            "g4_reachability",
            "primary",
        ),
        (
            "Reachability top-k",
            "reachability",
            "top-k",
            5,
            "g5_reachability_topk",
            "primary",
        ),
        (
            "Graph critic only",
            "critic graph",
            "top-k",
            5,
            "gc_flat_graph_critic",
            "post-hoc completion",
        ),
        (
            "Graph actor + critic",
            "reachability",
            "top-k",
            5,
            "gac_reachability_graph_critic",
            "post-hoc completion",
        ),
    ]
    ablation_rows = []
    ablation_provenance: dict[str, tuple[str, str]] = {}
    for method, relation, pruning, seeds, source_id, status in ablation_specs:
        if status == "development screen":
            value = phase1[source_id]["mean_interception_rate"]
            source_file = PHASE1_SOURCE
            source_key = f"policy={source_id}/mean_interception_rate"
        else:
            value = interception[source_id]["across_training_seeds"]["mean"]
            source_file = PRIMARY_SOURCE
            source_key = (
                f"hierarchical_statistics/interception_rate/{source_id}/across_training_seeds/mean"
            )
        ablation_rows.append([method, relation, pruning, seeds, value, status])
        ablation_provenance[method] = (source_file, source_key)
    _write_table_pair(
        output,
        "ablation_results",
        (
            "Representation ablations. One-seed rows are development screens; graph-critic "
            "seeds 3--4 are post-hoc completions."
        ),
        "tab:ablation",
        ["Method", "Relation", "Pruning", "Seeds", "Interception", "Status"],
        ablation_rows,
    )
    for row in ablation_rows:
        slug = row[0].lower().replace(" ", "_").replace("+", "plus")
        source_file, interception_key = ablation_provenance[str(row[0])]
        for column, value in zip(
            ("method", "relation", "pruning", "training_seeds", "interception", "status"),
            row,
            strict=True,
        ):
            _record(
                manifest,
                number_rows,
                claims,
                key=f"ablation.{slug}.{column}",
                metric="interception_rate" if column == "interception" else column,
                method=str(row[0]),
                training_seed=f"n={row[3]}",
                partition=str(row[5]),
                source_file=source_file,
                source_key=(
                    interception_key
                    if column == "interception"
                    else f"method metadata/{row[0]}/{column}"
                ),
                aggregation=(
                    "reported development screen"
                    if row[3] == 1
                    else "reported method metadata or mean across training seeds"
                ),
                generated_artifact="paper/tables/ablation_results.tex",
                value=value,
            )

    effect = primary["training_seed_paired_effects"]["generic_graph_minus_deepsets"][
        "interception_rate"
    ]
    for field in ("difference_mean", "difference_ci95_lower", "difference_ci95_upper"):
        _record(
            manifest,
            number_rows,
            claims,
            key=f"effects.distance_minus_deepsets.interception.{field}",
            metric="paired interception-rate difference",
            method="Distance relation",
            training_seed="n=5 paired training seeds",
            partition="stage3 sealed in-distribution",
            source_file=PRIMARY_SOURCE,
            source_key=f"training_seed_paired_effects/generic_graph_minus_deepsets/interception_rate/{field}",
            aggregation=(
                "paired bootstrap across five training seeds "
                "(10,000 resamples; metric seed 330+index)"
            ),
            generated_artifact="paper/manuscript.tex",
            value=effect[field],
        )
    graph_effect = primary["training_seed_paired_effects"]["graph_actor_critic_minus_distance"][
        "interception_rate"
    ]
    for field in ("difference_mean", "difference_ci95_lower", "difference_ci95_upper"):
        _record(
            manifest,
            number_rows,
            claims,
            key=f"effects.graph_actor_critic_minus_distance.interception.{field}",
            metric="paired interception-rate difference",
            method="Graph actor + graph critic",
            training_seed="n=5 paired training seeds (post-hoc completion)",
            partition="stage3 sealed in-distribution",
            source_file=PRIMARY_SOURCE,
            source_key=(
                "training_seed_paired_effects/graph_actor_critic_minus_distance/"
                f"interception_rate/{field}"
            ),
            aggregation=(
                "paired bootstrap across five training seeds "
                "(10,000 resamples; metric seed 330+index)"
            ),
            generated_artifact="paper/manuscript.tex",
            value=graph_effect[field],
        )
    scenario_effect = primary["scenario_level_mean_policy_paired_vs_heuristics"][
        "assignment_policy"
    ]["g2_relation_distance"]
    for field in ("difference_mean", "difference_ci95_lower", "difference_ci95_upper"):
        _record(
            manifest,
            number_rows,
            claims,
            key=f"effects.distance_minus_hungarian.interception.{field}",
            metric="paired scenario interception-rate difference",
            method="Distance relation",
            training_seed="mean policy across n=5 training seeds",
            partition="stage3 sealed in-distribution",
            source_file=PRIMARY_SOURCE,
            source_key=f"scenario_level_mean_policy_paired_vs_heuristics/assignment_policy/g2_relation_distance/{field}",
            aggregation="scenario-paired bootstrap across 100 sealed scenarios",
            generated_artifact="paper/manuscript.tex",
            value=scenario_effect[field],
        )

    learning_path = Path("runs/stage3_relation_distance_final_seed0/resolved_learning_config.yaml")
    learning = yaml.safe_load(learning_path.read_text(encoding="utf-8"))
    training_fields = (
        "algorithm",
        "actor_learning_rate",
        "critic_learning_rate",
        "anneal_learning_rate",
        "minimum_learning_rate",
        "entropy_coefficient",
        "value_loss_coefficient",
        "max_gradient_norm",
        "rollout_steps",
        "num_envs",
        "gamma",
        "gae_lambda",
        "clip_coefficient",
        "update_epochs",
        "num_minibatches",
        "total_environment_steps",
        "evaluation_interval",
        "checkpoint_interval",
    )
    for field in training_fields:
        _record(
            manifest,
            number_rows,
            claims,
            key=f"training.{field}",
            metric=field,
            method="Distance relation",
            training_seed="resolved seed-0 representative configuration",
            partition="training configuration",
            source_file=learning_path.as_posix(),
            source_key=field,
            aggregation="resolved configuration value",
            generated_artifact="paper/manuscript.tex",
            value=learning[field],
        )
    run_manifest_path = Path("runs/stage3_relation_distance_final_seed0/manifest.json")
    run_manifest = load_json(run_manifest_path)
    for field in (
        "package_version",
        "device",
        "torch_version",
        "cuda_version",
        "actor_parameter_count",
        "critic_parameter_count",
    ):
        _record(
            manifest,
            number_rows,
            claims,
            key=f"software_hardware.{field}",
            metric=field,
            method="Distance relation",
            training_seed="seed 0 manifest",
            partition="run metadata",
            source_file=run_manifest_path.as_posix(),
            source_key=field,
            aggregation="stored run manifest value",
            generated_artifact="paper/manuscript.tex",
            value=run_manifest[field],
        )
    _record(
        manifest,
        number_rows,
        claims,
        key="software_hardware.gpu",
        metric="GPU model",
        method="Distance relation",
        training_seed="Stage 3 environment",
        partition="preflight metadata",
        source_file="reports/stage3_preflight_audit.md",
        source_key="Reproducibility inventory/GPU",
        aggregation="recorded preflight hardware",
        generated_artifact="paper/manuscript.tex",
        value="NVIDIA GeForce RTX 5090",
    )
    for key, value in (
        ("bootstrap_resamples", 10000),
        ("primary_interception_bootstrap_seed", 300),
        ("paired_training_seed_interception_bootstrap_seed", 330),
        ("paired_scenario_bootstrap_seed", 360),
    ):
        _record(
            manifest,
            number_rows,
            claims,
            key=f"statistics.{key}",
            metric=key,
            method="Distance relation",
            training_seed="training seed is replicate",
            partition="statistical protocol",
            source_file=PRIMARY_SOURCE,
            source_key=f"notes/{key}",
            aggregation="frozen Stage 3 statistical protocol",
            generated_artifact="paper/manuscript.tex",
            value=value,
        )

    numbers = {
        "source_tag": "stage3-v0.3.0 plus post-hoc five-seed completion",
        "bootstrap": {
            "resamples": 10000,
            "hierarchical_metric_seed": "300 + metric index",
            "paired_training_seed_metric_seed": "330 + metric index",
            "paired_scenario_seed": 360,
            "replicate": "training seed",
        },
        "claims": claims,
        "primary": primary["hierarchical_statistics"],
        "ood": ood["configurations"],
    }
    write_json(Path(args.numbers_json), numbers)
    write_csv(Path(args.numbers_csv), number_rows)
    write_json(Path(args.manifest), {"entries": manifest})
    print(
        json.dumps(
            {
                "main_tables": 7,
                "supplementary_tables": 1,
                "manifest_entries": len(manifest),
                "claims": len(claims),
            },
            indent=2,
        )
    )
    return 0


def _write_table_pair(
    output: Path,
    name: str,
    caption: str,
    label: str,
    headers: list[str],
    rows: list[list[Any]],
    csv_rows: list[dict[str, Any]] | None = None,
) -> None:
    (output / f"{name}.tex").write_text(
        _latex_table(caption, label, headers, rows),
        encoding="utf-8",
    )
    if csv_rows is None:
        csv_rows = [
            {header: value for header, value in zip(headers, row, strict=True)} for row in rows
        ]
    write_csv(output / f"{name}.csv", csv_rows)


if __name__ == "__main__":
    raise SystemExit(main())
