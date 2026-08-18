# Journal scalability and robustness extension

This workflow uses protocol `journal_scalability_v2_active_count_spacing`. Earlier journal runs
under `runs/journal_extension`, evaluations under `outputs/journal_extension`, and
`reports/journal_extension/method_freeze.json` are retained for provenance but are invalid for
paper results: padded populations placed active defenders according to the eight-slot capacity
instead of spacing the active team across the defense line. Do not resume or combine those v1
artifacts. The code rejects the old freeze manifest and writes corrected artifacts to `_v2`
directories.

## Read this first: execution order

Run the numbered sections in this exact order:

1. Sections 1--3: preflight, tests, and smoke test.
2. Sections 4--6: train all six mixed methods for seeds 0--4 (30 runs total).
3. Section 7: verify all 30 checkpoints, freeze the method set once, and evaluate the five fixed
   methods.
4. Section 8: evaluate all six corrected mixed methods. If you just completed the fixed M2 and
   flat-IPPO commands, first run the fixed-count check at the end of Section 7. Continue to
   Section 8 only when it reports 85.
5. Sections 9--11: evaluate classical baselines, OOD conditions, top-k interventions, and runtime
   benchmarks.
6. Sections 12--13: compute statistics and generate tables and figures.
7. Section 14: compile and inspect the manuscript.
8. Section 15 is optional and separate from Journal v2. Use it only to complete the three
   original Stage 3 three-seed controls with missing seeds 3 and 4. It does not rerun seeds 0--2
   or any Journal v2 model.

Do not skip directly from training to test evaluation: Section 7 must first create
`reports/journal_extension_v2/method_freeze.json`. Create that freeze only once. If it already
exists, do not rerun the freeze command; continue with the first evaluation block that has not
been completed.

All commands below run sequentially in the foreground. Do not add `&`, `nohup`, `tmux`,
`screen`, or `disown`. Run commands from the repository root established in Section 1 unless a
section explicitly changes directory. Nothing in this workflow modifies `stage3-v0.3.0`.

Only these corrected directories may be used for journal results:

- training: `runs/journal_extension_v2`;
- evaluation: `outputs/journal_extension_v2`;
- reports: `reports/journal_extension_v2`;
- generated paper artifacts: `paper/journal_extension_v2`.

## 1. Preflight

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
set -e
conda run --no-capture-output -n zacks python -m scripts.journal_extension.preflight
```

## 2. Unit tests

```bash
conda run --no-capture-output -n zacks pytest -q
conda run --no-capture-output -n zacks ruff check .
conda run --no-capture-output -n zacks mypy src
```

## 3. Smoke tests

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.smoke_test
```

This checks fixed padding, mixed-population masks, stable observation/state shapes, and the
isolated observation-delay configuration. It does not train or evaluate a checkpoint.

## 4. Train mixed-population distance relation, seeds 0--4

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population distance --seed 0 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population distance --seed 1 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population distance --seed 2 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population distance --seed 3 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population distance --seed 4 --progress
```

TensorBoard events are written under `runs/journal_extension_v2/*/tensorboard`:

```bash
conda run --no-capture-output -n zacks tensorboard --logdir runs/journal_extension_v2 --port 6006
```

If a foreground run is interrupted, resume the same run without deleting its artifacts:

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population \
  distance --seed 0 --progress \
  --resume runs/journal_extension_v2/journal_v2_mixed_distance_seed0/checkpoints/interrupt.pt
```

## 5. Train DeepSets, seeds 0--4

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population deepsets --seed 0 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population deepsets --seed 1 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population deepsets --seed 2 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population deepsets --seed 3 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population deepsets --seed 4 --progress
```

## 6. Train full relation, reachability top-k, M2 MAPPO, and flat IPPO, seeds 0--4

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population relation_full --seed 0 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population relation_full --seed 1 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population relation_full --seed 2 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population relation_full --seed 3 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population relation_full --seed 4 --progress

conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population reachability_topk --seed 0 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population reachability_topk --seed 1 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population reachability_topk --seed 2 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population reachability_topk --seed 3 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population reachability_topk --seed 4 --progress

conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population m2 --seed 0 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population m2 --seed 1 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population m2 --seed 2 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population m2 --seed 3 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population m2 --seed 4 --progress

conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population flat_ippo --seed 0 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population flat_ippo --seed 1 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population flat_ippo --seed 2 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population flat_ippo --seed 3 --progress
conda run --no-capture-output -n zacks python -m scripts.journal_extension.train_mixed_population flat_ippo --seed 4 --progress
```

Every learned method receives the same 500,000-transition budget. The four training populations
rotate deterministically and validation averages all four populations with equal weight. The
8/40 condition is not present in training or validation.

Before proceeding, verify that all 30 corrected best checkpoints exist. This command prints
nothing and succeeds only when the complete matrix is present:

```bash
set -e
for method in distance relation_full deepsets reachability_topk m2 flat_ippo; do
  for seed in 0 1 2 3 4; do
    test -s "runs/journal_extension_v2/journal_v2_mixed_${method}_seed${seed}/checkpoints/best_mission.pt"
    test -s "runs/journal_extension_v2/journal_v2_mixed_${method}_seed${seed}/journal_run_summary.json"
  done
done
printf 'PASS: all 30 corrected mixed runs are complete.\n'
```

## 7. Freeze methods, then evaluate all fixed policies

The supplied checkpoint specification contains five frozen Stage 3 checkpoints for each retained
fixed baseline and all 30 mixed-population/ablation checkpoints. Do not edit it to point at
test-selected checkpoints.

```bash
if [[ -s reports/journal_extension_v2/method_freeze.json ]]; then
  printf 'Freeze already exists; leaving it unchanged.\n'
else
  conda run --no-capture-output -n zacks python -m scripts.journal_extension.freeze_methods \
    --checkpoints configs/journal_extension/checkpoints.template.json \
    --output reports/journal_extension_v2/method_freeze.json
fi
test -s reports/journal_extension_v2/method_freeze.json
```

The freeze command checks that every mixed checkpoint declares protocol
`journal_scalability_v2_active_count_spacing`, hashes every checkpoint, and refuses to overwrite
an existing freeze.

Run each fixed-policy training seed on identical final scenario seeds:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_population \
    --checkpoint "runs/stage3_relation_distance_final_seed${seed}/checkpoints/best_mission.pt" \
    --method distance --condition fixed --training-seed "${seed}" \
    --seed-file configs/evaluation/journal_test_seeds.json --partition test \
    --freeze-manifest reports/journal_extension_v2/method_freeze.json \
    --resume \
    --output "outputs/journal_extension_v2/population/fixed_distance_seed${seed}"
done
```

Evaluate the other structured fixed policies at all capacities:

```bash
for method in deepsets reachability_topk; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_population \
      --checkpoint "runs/stage3_${method}_final_seed${seed}/checkpoints/best_mission.pt" \
      --method "${method}" --condition fixed --training-seed "${seed}" \
      --seed-file configs/evaluation/journal_test_seeds.json --partition test \
      --freeze-manifest reports/journal_extension_v2/method_freeze.json \
      --resume \
      --output "outputs/journal_extension_v2/population/fixed_${method}_seed${seed}"
  done
done
```

Evaluate the fixed flat checkpoints only in the `4d12a` scenario, using their exact 4/20 padded
capacity:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_population \
    --checkpoint "runs/stage27_mappo_fixed_full_transfer_seed${seed}/checkpoints/best_mission.pt" \
    --method m2 --condition fixed --training-seed "${seed}" --populations 4d12a \
    --seed-file configs/evaluation/journal_test_seeds.json --partition test \
    --freeze-manifest reports/journal_extension_v2/method_freeze.json \
    --resume \
    --output "outputs/journal_extension_v2/population/fixed_m2_seed${seed}"

  conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_population \
    --checkpoint "runs/stage27_ippo_fixed_phaseb_full_seed${seed}/checkpoints/best_mission.pt" \
    --method flat_ippo --condition fixed --training-seed "${seed}" --populations 4d12a \
    --seed-file configs/evaluation/journal_test_seeds.json --partition test \
    --freeze-manifest reports/journal_extension_v2/method_freeze.json \
    --resume \
    --output "outputs/journal_extension_v2/population/fixed_flat_ippo_seed${seed}"
done
```

The Stage 3 structured actors are restored actor-only at changed capacities. Old flat Stage 3 M2
and IPPO checkpoints use the exact 4-defender/20-attacker padded observation layout while the
scenario schedules 12 attackers.

Immediately after the fixed M2/flat-IPPO loop, run the check below. The complete corrected fixed
matrix contains 85 evaluation units: 25 distance + 25 DeepSets + 25 reachability top-k + 5 M2 +
5 flat IPPO.

```bash
fixed_count=$(find outputs/journal_extension_v2/population \
  -path '*/fixed_*/*/journal_metadata.json' -type f | wc -l)
printf 'Fixed evaluation units: %s (expected 85)\n' "$fixed_count"
test "$fixed_count" -eq 85
```

If this check reports 10, only M2 and flat IPPO have been evaluated; run the distance, DeepSets,
and reachability top-k loops earlier in Section 7. If it reports another value below 85, rerun the
incomplete Section 7 loop with `--resume`. Continue to Section 8 only after the check passes. Do
not recreate the freeze and do not return to the protocol-v1 directories.

## 8. Evaluate mixed-population learned policies

```bash
for method in distance relation_full deepsets reachability_topk m2 flat_ippo; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_population \
      --checkpoint "runs/journal_extension_v2/journal_v2_mixed_${method}_seed${seed}/checkpoints/best_mission.pt" \
      --method "${method}" --condition mixed --training-seed "${seed}" \
      --seed-file configs/evaluation/journal_test_seeds.json --partition test \
      --freeze-manifest reports/journal_extension_v2/method_freeze.json \
      --resume \
      --output "outputs/journal_extension_v2/population/mixed_${method}_seed${seed}"
  done
done
```

These loops are sequential foreground loops; only one command runs at a time.

After the loop, verify 150 mixed evaluation units: 6 methods × 5 training seeds × 5 populations.

```bash
mixed_count=$(find outputs/journal_extension_v2/population \
  -path '*/mixed_*/*/journal_metadata.json' -type f | wc -l)
printf 'Mixed evaluation units: %s (expected 150)\n' "$mixed_count"
test "$mixed_count" -eq 150
```

**Next:** Section 9, classical baselines.

## 9. Evaluate classical baselines

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_baselines \
  --method assignment --seed-file configs/evaluation/journal_test_seeds.json \
  --partition test --freeze-manifest reports/journal_extension_v2/method_freeze.json \
  --output outputs/journal_extension_v2/population/hungarian

conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_baselines \
  --method random --seed-file configs/evaluation/journal_test_seeds.json \
  --partition test --freeze-manifest reports/journal_extension_v2/method_freeze.json \
  --output outputs/journal_extension_v2/population/random
```

These two commands produce 10 evaluation units: 2 baselines × 5 populations. Next, continue with
Section 10.

## 10. Run isolated OOD evaluation

```bash
for method in distance deepsets reachability_topk; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_ood \
      --checkpoint "runs/journal_extension_v2/journal_v2_mixed_${method}_seed${seed}/checkpoints/best_mission.pt" \
      --method "${method}" --condition mixed --training-seed "${seed}" \
      --seed-file configs/evaluation/journal_ood_seeds.json \
      --freeze-manifest reports/journal_extension_v2/method_freeze.json \
      --output "outputs/journal_extension_v2/ood/mixed_${method}_seed${seed}"
  done
done
```

Each condition changes one named factor: speed ratio, wave timing, attacker strategy, attack
sector, observation noise, observation delay, or missed-detection dropout. No bundled condition
is silently reported as a single-factor test.

This block produces 120 OOD evaluation units: 3 methods × 5 training seeds × 8 isolated
conditions. Next, continue with Section 11.

## 11. Run top-k, safety, and computational benchmarks

First evaluate the frozen-weight distance-pruning interventions for every training seed:

```bash
for topk in 1 2 4 0; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks python -m scripts.journal_extension.evaluate_population \
      --checkpoint "runs/journal_extension_v2/journal_v2_mixed_distance_seed${seed}/checkpoints/best_mission.pt" \
      --method distance --condition mixed --training-seed "${seed}" --actor-top-k "${topk}" \
      --seed-file configs/evaluation/journal_test_seeds.json --partition test \
      --freeze-manifest reports/journal_extension_v2/method_freeze.json \
      --resume \
      --output "outputs/journal_extension_v2/topk/topk${topk}_seed${seed}"
  done
done
```

`--actor-top-k 0` means no distance pruning. It is a frozen-weight intervention and must be
labeled as such. Then benchmark synchronized total and amortized latency, throughput, memory,
candidate relations, and retained relations:

```bash
for topk in 1 2 4 0; do
  conda run --no-capture-output -n zacks python -m scripts.journal_extension.benchmark_scaling \
    --checkpoint runs/journal_extension_v2/journal_v2_mixed_distance_seed0/checkpoints/best_mission.pt \
    --method distance --condition mixed --training-seed 0 --actor-top-k "${topk}" \
    --freeze-manifest reports/journal_extension_v2/method_freeze.json \
    --output "outputs/journal_extension_v2/benchmarks/distance_topk${topk}.json"
done

conda run --no-capture-output -n zacks python -m scripts.journal_extension.benchmark_scaling \
  --checkpoint runs/journal_extension_v2/journal_v2_mixed_relation_full_seed0/checkpoints/best_mission.pt \
  --method relation_full --condition mixed --training-seed 0 --actor-top-k 0 \
  --freeze-manifest reports/journal_extension_v2/method_freeze.json \
  --output outputs/journal_extension_v2/benchmarks/relation_full.json
```

Relation counts are population upper bounds with every active attacker observed; runtime masks can
produce fewer edges. This distinction is stored in each benchmark manifest.

The top-k evaluation loop produces 100 evaluation units: 4 interventions × 5 training seeds × 5
populations. The benchmark commands additionally produce five JSON files. After both parts finish,
continue with Section 12.

## 12. Compute bootstrap and safety statistics

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.compute_statistics \
  --input outputs/journal_extension_v2 \
  --output reports/journal_extension_v2/statistics.json \
  --per-seed reports/journal_extension_v2/per_seed_statistics.csv

conda run --no-capture-output -n zacks python -m scripts.journal_extension.summarize_safety \
  --statistics reports/journal_extension_v2/statistics.json \
  --output reports/journal_extension_v2/safety_statistics.json
```

Episodes are first averaged within training seed. Mean, sample standard deviation, median, IQR,
95% bootstrap confidence intervals, individual seeds, and paired differences are then computed
using training seed as the independent replicate.

Do not continue until both `reports/journal_extension_v2/statistics.json` and
`reports/journal_extension_v2/safety_statistics.json` exist. Then run Section 13.

## 13. Generate tables and figures

```bash
conda run --no-capture-output -n zacks python -m scripts.journal_extension.generate_tables \
  --statistics reports/journal_extension_v2/statistics.json \
  --per-seed reports/journal_extension_v2/per_seed_statistics.csv \
  --benchmarks outputs/journal_extension_v2/benchmarks \
  --output paper/journal_extension_v2/tables

conda run --no-capture-output -n zacks python -m scripts.journal_extension.generate_figures \
  --tables paper/journal_extension_v2/tables \
  --output paper/journal_extension_v2/figures
```

The generators emit nine CSV/LaTeX table pairs and eight PDF/PNG Matplotlib figure pairs.

Inspect generated files before compiling:

```bash
find paper/journal_extension_v2/tables -maxdepth 1 -type f | sort
find paper/journal_extension_v2/figures -maxdepth 1 -type f | sort
```

Then continue with Section 14.

## 14. Compile the manuscript

Only replace the explicit pending-results text after all five-seed matrices above are complete.

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript.tex
cd ..
```

Check the final repository state:

```bash
git status --short
git diff --check
```

The workflow is complete only after the generated statistics, tables, and figures have been
inspected and the manuscript compiles without a LaTeX error.

## 15. Optional: complete the original Stage 3 three-seed controls to five seeds

This section is **not** part of Journal Extension v2; all Journal v2 learned methods already have
five seeds. It completes only the three rows in the original Stage 3 primary table that currently
have seeds 0--2:

| Stage 3 row | Existing | Train now | Additional training |
|---|---:|---:|---:|
| M1 MAPPO diagnostic | 0--2 | 3--4 | two 51.2k fixed-team runs |
| Flat actor + graph critic | 0--2 | 3--4 | two 200k bridges + two 500k finals |
| Graph actor + graph critic | 0--2 | 3--4 | two 200k bridges + two 500k finals |

This is a post-hoc seed-count completion because the original three-seed sealed results have
already been observed. Keep it separate from the original frozen Stage 3 result. Equalizing the
number of seeds does **not** make M1 curriculum-matched: M1 remains a short Stage 2.7 diagnostic.

All commands below are sequential foreground commands. Do not add `&`, `nohup`, `tmux`, `screen`,
or `disown`. They skip a missing-seed run only when both its retained checkpoint and expected final
step are present, and they never touch completed seeds 0--2.

### 15.1 Verify the existing seeds before starting

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
set -e

for seed in 0 1 2; do
  test -s "runs/mappo_fixed_seed${seed}/checkpoints/best.pt"
  for method in flat_graph_critic reachability_graph_critic; do
    test -s "runs/stage3_${method}_phaseb_seed${seed}/checkpoints/best_mission.pt"
    test -s "runs/stage3_${method}_final_seed${seed}/checkpoints/best_mission.pt"
  done
done
printf 'PASS: retained seeds 0--2 exist; only seeds 3 and 4 are required.\n'
```

### 15.2 Train only M1 seeds 3 and 4

```bash
set -e
for seed in 3 4; do
  run="runs/mappo_fixed_seed${seed}"
  metrics="${run}/training_metrics.csv"
  last_step=0
  [[ -s "$metrics" ]] && last_step="$(tail -n 1 "$metrics" | cut -d, -f1)"
  if [[ -s "${run}/checkpoints/best.pt" && "$last_step" == "51200" ]]; then
    printf 'SKIP complete M1 seed %s\n' "$seed"
    continue
  fi
  if [[ -e "$run" ]]; then
    printf 'ERROR: incomplete run %s exists; resume it using the instructions below.\n' "$run" >&2
    continue
  fi
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_fixed_team.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "mappo_fixed_seed${seed}" \
    --seed "$seed" --total-steps 51200 \
    --progress --tensorboard --plot-training
done
```

### 15.3 Train only graph-critic Phase-B seeds 3 and 4

Both graph-critic rows require the same 200k bridge used by their existing seeds 0--2.

```bash
set -e
for method in flat_graph_critic reachability_graph_critic; do
  learning_config="configs/learning/stage3_${method}.yaml"
  for seed in 3 4; do
    run="runs/stage3_${method}_phaseb_seed${seed}"
    metrics="${run}/training_metrics.csv"
    last_step=0
    [[ -s "$metrics" ]] && last_step="$(tail -n 1 "$metrics" | cut -d, -f1)"
    if [[ -s "${run}/checkpoints/best_mission.pt" && "$last_step" == "200000" ]]; then
      printf 'SKIP complete %s Phase-B seed %s\n' "$method" "$seed"
      continue
    fi
    if [[ -e "$run" ]]; then
      printf 'ERROR: incomplete run %s exists; resume it using the instructions below.\n' "$run" >&2
      continue
    fi
    conda run --no-capture-output -n zacks \
      python -m uav_swarm_defense.cli.train \
      --learning-config "$learning_config" \
      --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
      --run-name "stage3_${method}_phaseb_seed${seed}" \
      --seed "$seed" --total-steps 200000 \
      --progress --tensorboard --plot-training
  done
done
```

### 15.4 Train only graph-critic final seeds 3 and 4

Run this only after Section 15.3 completes. Each final run transfers actor and critic from the
same-seed Phase-B checkpoint, resets optimizer state, and trains for another 500k transitions.

```bash
set -e
for method in flat_graph_critic reachability_graph_critic; do
  learning_config="configs/learning/stage3_${method}.yaml"
  for seed in 3 4; do
    parent="runs/stage3_${method}_phaseb_seed${seed}/checkpoints/best_mission.pt"
    run="runs/stage3_${method}_final_seed${seed}"
    test -s "$parent"
    metrics="${run}/training_metrics.csv"
    last_step=0
    [[ -s "$metrics" ]] && last_step="$(tail -n 1 "$metrics" | cut -d, -f1)"
    if [[ -s "${run}/checkpoints/best_mission.pt" && "$last_step" == "500000" ]]; then
      printf 'SKIP complete %s final seed %s\n' "$method" "$seed"
      continue
    fi
    if [[ -e "$run" ]]; then
      printf 'ERROR: incomplete run %s exists; resume it using the instructions below.\n' "$run" >&2
      continue
    fi
    conda run --no-capture-output -n zacks \
      python -m uav_swarm_defense.cli.train \
      --learning-config "$learning_config" \
      --env-config configs/stage2/fixed_team_multi_wave.yaml \
      --run-name "stage3_${method}_final_seed${seed}" \
      --seed "$seed" --total-steps 500000 \
      --initialize-from "$parent" --transfer-mode actor_and_critic \
      --progress --tensorboard --plot-training
  done
done
```

If a newly created seed-3/4 run is interrupted, do not repeat its fresh-start command. Resume it
in the foreground using the same learning/environment config, run name, seed, and total-step value,
and append:

```text
--resume runs/<run-name>/checkpoints/latest.pt
```

Do not combine `--resume` with `--initialize-from`; the resume checkpoint already contains the
transferred model and optimizer state.

### 15.5 Verify that every original learned row now has five training checkpoints

```bash
set -e
for seed in 0 1 2 3 4; do
  test -s "runs/stage27_ippo_fixed_phaseb_full_seed${seed}/checkpoints/best_mission.pt"
  test -s "runs/stage27_mappo_fixed_full_transfer_seed${seed}/checkpoints/best_mission.pt"
  test -s "runs/stage3_deepsets_final_seed${seed}/checkpoints/best_mission.pt"
  test -s "runs/stage3_relation_distance_final_seed${seed}/checkpoints/best_mission.pt"
  test -s "runs/stage3_reachability_final_seed${seed}/checkpoints/best_mission.pt"
  test -s "runs/stage3_reachability_topk_final_seed${seed}/checkpoints/best_mission.pt"
  test -s "runs/mappo_fixed_seed${seed}/checkpoints/best.pt"
  test -s "runs/stage3_flat_graph_critic_final_seed${seed}/checkpoints/best_mission.pt"
  test -s "runs/stage3_reachability_graph_critic_final_seed${seed}/checkpoints/best_mission.pt"
done
printf 'PASS: every original learned Stage 3 row has five training checkpoints.\n'
```

### 15.6 Evaluate only the six new checkpoints

Do not rerun `scripts/run_stage3_sealed.py`: it is a once-only command and intentionally refuses
to overwrite the original frozen directory. The following command evaluates only seeds 3 and 4
for M1 and the two graph-critic rows, using the same 100 Stage 3 sealed scenarios. It writes to a
new extension directory and does not modify `outputs/stage3/sealed_primary`.

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
conda run --no-capture-output -n zacks \
  python scripts/resume_stage3_five_seed_evaluation.py --device cuda
```

This command is resumable at checkpoint granularity. It validates each checkpoint's 100 protected
episode seeds, prints `SKIP complete` for valid existing outputs, evaluates only missing or
incomplete checkpoint outputs, and then writes the combined `paired_episode_metrics.csv` and
`comparison_summary.json`. It also imports the `uav_swarm_defense_fast` source tree directly, so a
stale `PYTHONPATH` or editable installation of another repository copy cannot select the wrong
checkpoint schema.

Because these two extra seeds were decided after observing the original result, describe this as
a post-hoc five-seed completion, not as part of the original pre-freeze test access.

### 15.7 Merge without changing the original sealed matrix, then recompute statistics

The merge helper validates the exact six expected policies, 100 episodes per policy, identical
scenario seeds, and absence of duplicate policy/scenario rows. It refuses to overwrite a previous
completion output.

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast

conda run --no-capture-output -n zacks \
  env PYTHONPATH="$PWD/src" \
  python scripts/merge_stage3_five_seed_completion.py \
  --base outputs/stage3/sealed_primary/paired_episode_metrics.csv \
  --extension outputs/stage3/five_seed_extension/paired_episode_metrics.csv \
  --output outputs/stage3/five_seed_completion/paired_episode_metrics.csv

conda run --no-capture-output -n zacks \
  env PYTHONPATH="$PWD/src" \
  python scripts/analyze_stage3_validation.py \
  --five-seed-controls \
  --output outputs/stage3/five_seed_completion/validation_summary.json

conda run --no-capture-output -n zacks \
  env PYTHONPATH="$PWD/src" \
  python scripts/analyze_stage3_primary.py \
  --input outputs/stage3/five_seed_completion/paired_episode_metrics.csv \
  --output outputs/stage3/five_seed_completion/stage3_primary_statistics.json \
  --five-seed-controls
```

Verify the result declares five independent training seeds for all three completed controls:

```bash
conda run --no-capture-output -n zacks python -c \
  "import json; p='outputs/stage3/five_seed_completion/stage3_primary_statistics.json'; d=json.load(open(p)); keys=('c0_m1_mappo','gc_flat_graph_critic','gac_reachability_graph_critic'); print({k:d['training_seed_counts'][k] for k in keys}); assert all(d['training_seed_counts'][k] == 5 for k in keys)"
```

Expected output:

```text
{'c0_m1_mappo': 5, 'gc_flat_graph_critic': 5, 'gac_reachability_graph_critic': 5}
```

Do not relabel the manuscript rows as five-seed results until this check passes and the new
seed-level values, safety metrics, and confidence intervals have been inspected. The versioned
completion statistics deliberately do not overwrite the original frozen Stage 3 statistics.
