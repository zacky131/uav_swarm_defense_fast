"""Recompute Rev12 manuscript tables from five-seed episode exports.

This analysis does not train or evaluate policies and never changes frozen inputs.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from scripts.kbs.rev10 import MANIFESTS, checkpoint, sha256

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/kbs_rev10"
PAPER = ROOT / "paper"
METHODS = (
    "nearest_k1",
    "original_k2",
    "filtered_mlp_k1",
    "reachability_matched_k1",
    "random_k1",
    "shared_k1",
)
LABELS = {
    "nearest_k1": r"Nearest $k=1$",
    "original_k2": r"Original $k=2$",
    "filtered_mlp_k1": r"Filtered MLP $k=1$",
    "reachability_matched_k1": r"Matched analytical $k=1$",
    "random_k1": r"Random $k=1$",
    "shared_k1": r"Shared-message $k=1$",
}
METRICS = (
    "interception_rate",
    "perfect_defense",
    "collision_contact_time_seconds",
    "collision_contact_fraction",
    "boundary_contact_fraction",
    "total_energy_consumed",
)
EXPECTED = {"common": 100, "bank": 400, "additional500": 500, "sealed": 1000}
SCENARIO_SETS: dict[str, set[int]] = {}


def verify_sealed_bindings() -> None:
    freeze = json.loads((PAPER / "reproducibility/sealed_eval_manifest/freeze.json").read_text())
    manifest_hash = sha256(MANIFESTS["sealed"])
    checkpoint_record = PAPER / "reproducibility/checkpoint_hashes/rev10_selected.json"
    assert freeze["N"] == EXPECTED["sealed"]
    assert freeze["manifest_sha256"] == manifest_hash
    assert freeze["checkpoint_record_sha256"] == sha256(checkpoint_record)
    for method in METHODS:
        for seed in range(5):
            binding_path = OUT / "sealed" / f"{method}_seed{seed}/rev10_binding.json"
            binding = json.loads(binding_path.read_text())
            assert binding == {
                "manifest_sha256": manifest_hash,
                "checkpoint_sha256": sha256(checkpoint(method, seed)),
                "method": method,
                "training_seed": seed,
                "partition": "sealed",
            }, binding_path


def path(partition: str, method: str, seed: int) -> Path:
    if method in ("filtered_mlp_k1", "reachability_matched_k1") or partition == "sealed":
        return OUT / partition / f"{method}_seed{seed}" / "episode_metrics.csv"
    if partition == "additional500":
        return (
            ROOT
            / "outputs/kbs_final_untouched_bank"
            / method
            / f"{method}_seed{seed}/episode_metrics.csv"
        )
    if method in ("nearest_k1", "original_k2"):
        name = "k1" if method == "nearest_k1" else "k2"
        directory = "topk_common" if partition == "common" else "topk_confirmatory"
        return (
            ROOT
            / "outputs/kbs_final_strengthening"
            / directory
            / f"{name}_seed{seed}/episode_metrics.csv"
        )
    name = "random_k1" if method == "random_k1" else "untyped_k1"
    return (
        ROOT
        / "outputs/kbs_final_mechanism_ablations"
        / partition
        / f"{name}_seed{seed}/episode_metrics.csv"
    )


def summarize(partition: str, method: str) -> dict:
    seed_records = []
    for seed in range(5):
        source = path(partition, method, seed)
        with source.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == EXPECTED[partition], (source, len(rows))
        scenario_seeds = {int(row["episode_seed"]) for row in rows}
        assert len(scenario_seeds) == EXPECTED[partition], (source, "duplicate scenario")
        if partition in SCENARIO_SETS:
            assert scenario_seeds == SCENARIO_SETS[partition], (
                source,
                "scenario set differs within partition",
            )
        else:
            SCENARIO_SETS[partition] = scenario_seeds
        record = {"seed": seed, "source": str(source.relative_to(ROOT))}
        for metric in METRICS:
            values = np.array(
                [
                    float(row[metric] == "True")
                    if row[metric] in ("True", "False")
                    else float(row[metric])
                    for row in rows
                ],
                dtype=float,
            )
            assert np.isfinite(values).all(), (source, metric)
            record[metric] = float(values.mean())
        seed_records.append(record)
    result = {"seeds": seed_records}
    for metric in METRICS:
        values = np.array([record[metric] for record in seed_records])
        result[metric] = {
            "mean": float(values.mean()),
            "sample_sd": float(values.std(ddof=1)),
            "seed_means": values.tolist(),
        }
    return result


def fmt(pair: dict, digits: int = 3) -> str:
    return f"{pair['mean']:.{digits}f} ({pair['sample_sd']:.{digits}f})"


def main() -> None:
    verify_sealed_bindings()
    results = {
        partition: {method: summarize(partition, method) for method in METHODS}
        for partition in EXPECTED
    }
    rng = np.random.default_rng(12012)
    contrasts = {}
    x = np.array(results["sealed"]["nearest_k1"]["interception_rate"]["seed_means"])
    for method in METHODS[1:]:
        y = np.array(results["sealed"][method]["interception_rate"]["seed_means"])
        bootstrap = rng.choice(x, (10000, 5), replace=True).mean(axis=1) - rng.choice(
            y, (10000, 5), replace=True
        ).mean(axis=1)
        contrasts[method] = {
            "nearest_minus_comparator": float(x.mean() - y.mean()),
            "independent_seed_bootstrap_ci95": np.quantile(bootstrap, (0.025, 0.975)).tolist(),
        }
    result_path = PAPER / "reproducibility/rev12_results.json"
    result_path.write_text(
        json.dumps({"results": results, "sealed_contrasts": contrasts}, indent=2) + "\n"
    )

    matched = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Matched-control interception: mean (sample SD) over five independent training seeds. Common, bank, and additional evaluations reuse previously accessed scenario partitions; the sealed column uses 1,000 newly frozen scenarios per policy.}",
        r"\label{tab:rev12-matched}",
        r"\small",
        r"\begin{tabular}{lccccr}",
        r"\toprule",
        r"Method & Common (100) & Bank (400) & Additional (500) & Sealed (1,000) & Actor parameters \\",
        r"\midrule",
    ]
    for method in ("nearest_k1", "filtered_mlp_k1", "reachability_matched_k1"):
        count = 35500 if method == "filtered_mlp_k1" else 70164
        values = [fmt(results[p][method]["interception_rate"]) for p in EXPECTED]
        matched.append(f"{LABELS[method]} & " + " & ".join(values) + f" & {count:,} " + r"\\")
    matched += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (PAPER / "tables/rev12_matched_controls.tex").write_text("\n".join(matched) + "\n")

    sealed = [
        r"\begin{table*}[t]",
        r"\centering",
        r"\caption{Fresh sealed frozen-policy evaluation on 1,000 same-distribution scenarios. Each cell is the mean (sample SD) across five training-seed means; contact time is seconds per episode, and energy is the logged normalized consumption. Episodes are not treated as independent training replicates.}",
        r"\label{tab:rev12-sealed}",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r"Method & Interception & Perfect defense & Contact time (s) & Contact fraction & Boundary fraction & Energy \\",
        r"\midrule",
    ]
    for method in METHODS:
        values = [fmt(results["sealed"][method][metric]) for metric in METRICS]
        sealed.append(f"{LABELS[method]} & " + " & ".join(values) + r"\\")
    sealed += [r"\bottomrule", r"\end{tabular}", r"\end{table*}"]
    (PAPER / "tables/rev12_sealed.tex").write_text("\n".join(sealed) + "\n")

    seed_rows = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Sealed-test interception for individual training seeds (1,000 scenarios each).}",
        r"\label{tab:rev12-sealed-seeds}",
        r"\small",
        r"\begin{tabular}{lccccc}",
        r"\toprule",
        r"Method & 0 & 1 & 2 & 3 & 4 \\",
        r"\midrule",
    ]
    for method in METHODS:
        values = results["sealed"][method]["interception_rate"]["seed_means"]
        seed_rows.append(f"{LABELS[method]} & " + " & ".join(f"{v:.4f}" for v in values) + r"\\")
    seed_rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tables/rev12_sealed_seed_levels.tex").write_text("\n".join(seed_rows) + "\n")
    control_rows = [
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{New-control interception by training seed on the three previously accessed scenario partitions.}",
        r"\label{tab:rev12-control-seeds}",
        r"\small",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Control & Partition & 0 & 1 & 2 & 3 & 4 \\",
        r"\midrule",
    ]
    for method in ("filtered_mlp_k1", "reachability_matched_k1"):
        for partition in ("common", "bank", "additional500"):
            values = results[partition][method]["interception_rate"]["seed_means"]
            partition_label = {
                "common": "Common (100)",
                "bank": "Bank (400)",
                "additional500": "Additional (500)",
            }[partition]
            control_rows.append(
                f"{LABELS[method]} & {partition_label} & "
                + " & ".join(f"{value:.4f}" for value in values)
                + r"\\"
            )
        if method == "filtered_mlp_k1":
            control_rows.append(r"\midrule")
    control_rows += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (PAPER / "tables/rev12_control_seed_levels.tex").write_text(
        "\n".join(control_rows) + "\n"
    )
    print(f"Verified 4 partitions x 6 methods x 5 seeds; wrote {result_path}")


if __name__ == "__main__":
    main()
