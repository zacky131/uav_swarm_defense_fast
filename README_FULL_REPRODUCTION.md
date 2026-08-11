# Full Training, Evaluation, and Paper Reproduction

This guide reproduces the Stage 3 paper from a clean checkout: Stage 2
controls, Stage 3 curricula, sealed and out-of-distribution (OOD) evaluation,
statistics, graphs, tables, and the manuscript PDF. It is intentionally
separate from [`paper/README.md`](paper/README.md), which is the shorter,
paper-only workflow for already-frozen experiment outputs.

The complete core run contains 87 learned-policy training runs and
approximately 28.75 million environment transitions. Runtime depends heavily
on the GPU, CPU, and storage system. Run each phase in the foreground and
inspect it before opening the next evaluation partition.

```text
environment + tests
        |
Stage 2 controls (IPPO, MAPPO M1/M2)
        |
Stage 3 development curricula and encoder screen
        |
Stage 3 final curricula and graph-critic controls
        |
freeze methods and selected checkpoints
        |
sealed in-distribution evaluation (once)
        |
OOD evaluation + statistics + performance + sparsity
        |
reproducibility archive + paper tables/figures/PDF
```

## 1. Requirements and a clean worktree

The reference commands use:

- Linux with Bash;
- Conda environment name `zacks`;
- an NVIDIA CUDA GPU for the sealed, OOD, and sparsity evaluations;
- enough storage for `runs/`, `outputs/`, and `artifacts/`;
- the `paper-relation-graph-manuscript` branch.

Training and evaluation launchers deliberately refuse to overwrite existing
run or output directories. A detached worktree is the safest way to perform a
fresh reproduction without touching an existing result tree:

```bash
cd /path/to/Reachability_aware_UAV_Swarm_Defense
git worktree add --detach \
  ../uav_swarm_defense_full_reproduction \
  paper-relation-graph-manuscript
cd ../uav_swarm_defense_full_reproduction
```

If the branch is already checked out elsewhere, the detached worktree still
uses the exact selected commit. Record it before starting:

```bash
git rev-parse HEAD
git status --short
```

Do not reuse a directory containing old `runs/` or `outputs/`. Those paths are
Git-ignored, so `git status` cannot prove that they are absent.

## 2. Install and validate

The setup script installs the package while preserving the PyTorch build
already present in the Conda environment:

```bash
bash scripts/setup_zacks.sh

conda run -n zacks python --version
conda run -n zacks python -c \
  "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_name(0))"

conda run -n zacks python -m uav_swarm_defense.cli.validate_env \
  --config configs/easy_debug.yaml
conda run -n zacks python -m uav_swarm_defense.cli.inspect_spaces \
  --config configs/default.yaml

conda run -n zacks pytest -q
conda run -n zacks ruff check .
conda run -n zacks mypy src
```

The tests must pass before training. If CUDA is unavailable, development
training can use CPU, but the frozen evaluation scripts below explicitly
request CUDA and the reported latency numbers will not be comparable.

### 2.1 Live progress, TensorBoard, and static plots

The paper configurations disable TensorBoard by default, and ordinary
`conda run` captures output until its child exits. The training commands below
therefore use four monitoring options:

- `conda run --no-capture-output` streams output immediately;
- `--progress` displays environment steps, interception, rollout return, and
  throughput, plus each periodic validation result;
- `--tensorboard` overrides the configuration and writes event files below
  `runs/RUN/tensorboard/`;
- `--plot-training` writes `training_dashboard.png` and
  `training_dashboard.pdf` below `runs/RUN/reports/` after training.

Start TensorBoard in a second terminal:

```bash
cd /path/to/uav_swarm_defense_full_reproduction
conda run --no-capture-output -n zacks tensorboard \
  --logdir runs \
  --port 6006
```

Open <http://localhost:6006>. On a remote machine, forward port 6006 through
SSH rather than exposing TensorBoard publicly. TensorBoard can remain running
while the sequential seed loop creates new run directories.

Static dashboards can also be regenerated later from the CSV logs, including
for runs that were trained without TensorBoard:

```bash
conda run -n zacks python -m uav_swarm_defense.cli.plot_training \
  runs/stage27_ippo_bridge_seed{0,1,2,3,4} \
  --output-dir outputs/training_visualizations/ippo_bridge
```

## 3. Reproduce the Stage 2 controls

All loops below run sequentially. Each training seed is an independent
replicate. Validation seeds select checkpoints during training; final-test
seeds are not used by the trainer.

### 3.1 IPPO curriculum: bridge, mixed bridge, final

Train five 150k-transition bridge runs:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/ippo_bridge.yaml \
    --env-config configs/stage2/fixed_layout_curriculum.yaml \
    --run-name "stage27_ippo_bridge_seed${seed}" \
    --seed "${seed}" \
    --progress --tensorboard --plot-training
done
```

Transfer each actor and critic to the 200k-transition mixed curriculum:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/ippo_mixed_bridge.yaml \
    --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
    --run-name "stage27_ippo_mixed_bridge_seed${seed}" \
    --seed "${seed}" \
    --initialize-from \
      "runs/stage27_ippo_bridge_seed${seed}/checkpoints/best_mission.pt" \
    --transfer-mode actor_and_critic \
    --progress --tensorboard --plot-training
done
```

Transfer to five 500k-transition fixed-team final runs:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/ippo_fixed_team_long.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "stage27_ippo_fixed_phaseb_full_seed${seed}" \
    --seed "${seed}" \
    --initialize-from \
      "runs/stage27_ippo_mixed_bridge_seed${seed}/checkpoints/best_mission.pt" \
    --transfer-mode actor_and_critic \
    --progress --tensorboard --plot-training
done
```

### 3.2 MAPPO M2 curriculum and transfer control

Train five team-value bridge runs:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_bridge.yaml \
    --env-config configs/stage2/fixed_layout_curriculum.yaml \
    --run-name "stage27_mappo_m2_bridge_seed${seed}" \
    --seed "${seed}" \
    --progress --tensorboard --plot-training
done
```

Train both the actor-and-critic transfer and actor-only transfer controls:

```bash
for seed in 0 1 2 3 4; do
  parent="runs/stage27_mappo_m2_bridge_seed${seed}/checkpoints/best_mission.pt"

  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_fixed_team_long.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "stage27_mappo_fixed_full_transfer_seed${seed}" \
    --seed "${seed}" \
    --initialize-from "${parent}" \
    --transfer-mode actor_and_critic \
    --progress --tensorboard --plot-training

  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_fixed_team_long.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "stage27_mappo_fixed_actor_only_seed${seed}" \
    --seed "${seed}" \
    --initialize-from "${parent}" \
    --transfer-mode actor_only \
    --progress --tensorboard --plot-training
done
```

Train the three short M1 agent-conditioned critic controls:

```bash
for seed in 0 1 2; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_fixed_team.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "mappo_fixed_seed${seed}" \
    --seed "${seed}" \
    --progress --tensorboard --plot-training
done
```

Inspect a representative structural contract and checkpoint:

```bash
conda run -n zacks python -m \
  uav_swarm_defense.cli.inspect_learning_layout \
  --env-config configs/stage2/fixed_team_multi_wave.yaml

conda run -n zacks python -m \
  uav_swarm_defense.cli.inspect_graph_checkpoint \
  runs/stage27_mappo_fixed_full_transfer_seed0/checkpoints/best_mission.pt
```

At this point there should be 33 Stage 2 training run directories: 15 IPPO,
15 M2 MAPPO, and 3 M1 MAPPO.

### 3.3 Existing or interrupted run directories

If `runs/stage27_ippo_bridge_seed0` already exists, the trainer intentionally
refuses to overwrite it. Inspect its status first:

```bash
tail -n 3 runs/stage27_ippo_bridge_seed0/training_metrics.csv
ls runs/stage27_ippo_bridge_seed0/checkpoints
```

Resume an interrupted run by repeating its original command and appending
`--resume runs/stage27_ippo_bridge_seed0/checkpoints/latest.pt`.

If the existing run is already complete, proceed to the next curriculum phase
or use a new run name for an independent rerun. Do not add `--overwrite` merely
to make the error disappear.

## 4. Reproduce Stage 3 development

The guarded matrix launcher prints its exact commands unless `--execute` is
present. Always inspect a phase first:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py retained_bridge
```

Then train four retained encoders over five seeds on the 200k-transition mixed
curriculum:

```bash
conda run --no-capture-output -n zacks python scripts/run_stage3_matrix.py \
  retained_bridge --max-parallel 1 --monitor --execute
```

`--max-parallel 1` is the conservative, deterministic-resource setting.
Increase it only if the machine has enough independent GPU/CPU capacity; see
Section 12. `--monitor` enables TensorBoard events and end-of-run dashboards
for matrix jobs. Their ordinary text output is saved under
`outputs/stage3/logs/`.

If a matrix was interrupted, preserve its partial run directories and resume
every structurally valid job from its coherent `latest.pt` checkpoint:

```bash
conda run --no-capture-output -n zacks python scripts/run_stage3_matrix.py \
  retained_bridge --max-parallel 1 --monitor --resume-incomplete --execute
```

The resume flag is explicit: without it, the launcher continues to stop on any
partial directory. It never selects `interrupt.pt`, because that checkpoint
may have been written in the middle of rollout collection.

Train the two one-seed development-screen encoders:

```bash
conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.train \
  --learning-config configs/learning/stage3_relation_full.yaml \
  --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
  --run-name stage3_p1_relation_full_phaseb_seed0 \
  --seed 0 \
  --progress --tensorboard --plot-training

conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.train \
  --learning-config configs/learning/stage3_attention.yaml \
  --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
  --run-name stage3_p1_attention_phaseb_seed0 \
  --seed 0 \
  --progress --tensorboard --plot-training
```

Evaluate the development heuristics and encoder screen only on the development
seed partition:

```bash
conda run -n zacks python -m \
  uav_swarm_defense.cli.compare_algorithms \
  --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
  --seed-file configs/evaluation/stage3_development_seeds.json \
  --heuristics random assignment_policy earliest_penetration reachability_greedy \
  --output outputs/stage3/phase1_heuristics \
  --device cuda

conda run -n zacks python -m \
  uav_swarm_defense.cli.compare_algorithms \
  --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
  --seed-file configs/evaluation/stage3_development_seeds.json \
  --checkpoints \
    runs/stage3_p1_deepsets_phaseb_seed0/checkpoints/best_mission.pt \
    runs/stage3_p1_relation_full_phaseb_seed0/checkpoints/best_mission.pt \
    runs/stage3_p1_relation_distance_phaseb_seed0/checkpoints/best_mission.pt \
    runs/stage3_p1_attention_phaseb_seed0/checkpoints/best_mission.pt \
    runs/stage3_p1_reachability_phaseb_seed0/checkpoints/best_mission.pt \
  --output outputs/stage3/phase1_development \
  --device cuda
```

Do not use either sealed seed file in this development step.

## 5. Train the Stage 3 final and graph-critic matrices

Train the four retained encoders over five seeds on the 500k-transition final
curriculum:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py primary_final
conda run --no-capture-output -n zacks python scripts/run_stage3_matrix.py \
  primary_final --max-parallel 1 --monitor --execute
```

Train the flat-actor/graph-critic and reachability-actor/graph-critic controls
over three seeds, first for 200k bridge transitions and then 500k final
transitions:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py critic_bridge
conda run --no-capture-output -n zacks python scripts/run_stage3_matrix.py \
  critic_bridge --max-parallel 1 --monitor --execute

conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py critic_final
conda run --no-capture-output -n zacks python scripts/run_stage3_matrix.py \
  critic_final --max-parallel 1 --monitor --execute
```

Summarize the validation-selected bridge checkpoints:

```bash
conda run -n zacks python scripts/analyze_stage3_validation.py
```

The complete experiment tree now contains 54 Stage 3 training runs: 40
retained bridge/final runs, 12 graph-critic bridge/final controls, and 2
one-seed development screens.

## 6. Freeze before opening sealed seeds

Review:

- `outputs/stage3/phase1_development/comparison_summary.json`;
- `outputs/stage3/validation_summary.json`;
- each final run's `manifest.json`, `training_metrics.csv`,
  `evaluation_metrics.csv`, and `reports/run_summary.md`;
- the selected `checkpoints/best_mission.pt` files.

Confirm that the matrix launcher reports no pending jobs:

```bash
for phase in retained_bridge primary_final critic_bridge critic_final; do
  conda run --no-capture-output -n zacks \
    python scripts/run_stage3_matrix.py "${phase}"
done
```

No output means all guarded jobs are complete. Before sealed evaluation,
freeze the method list, checkpoint rule, and selected checkpoint paths. Do not
choose a different checkpoint after inspecting sealed results.

## 7. Run the sealed in-distribution evaluation once

The sealed launcher checks all required Stage 2 and Stage 3 checkpoints and
refuses to overwrite `outputs/stage3/sealed_primary`.

```bash
conda run -n zacks python scripts/run_stage3_sealed.py
conda run -n zacks python scripts/analyze_stage3_primary.py
```

The key outputs are:

- `outputs/stage3/sealed_primary/paired_episode_metrics.csv`;
- `outputs/stage3/sealed_primary/comparison_summary.json`;
- `outputs/stage3/stage3_primary_statistics.json`.

For a matching software/hardware stack, the principal frozen means should be
close to the paper values: distance relation `0.844`, DeepSets `0.459`, flat
IPPO `0.309`, full reachability relation `0.478`, reachability top-k `0.546`,
graph-critic-only `0.211`, and graph actor plus graph critic `0.887`.
Floating-point and hardware differences may change low-order digits, but a
large discrepancy should be diagnosed before proceeding.

## 8. Run and aggregate the OOD suite

The OOD launcher evaluates eight environment configurations. It reuses the
frozen distance-relation control and tests reachability top-k as the proposed
method:

```bash
conda run -n zacks python scripts/run_stage3_ood.py \
  --proposed reachability_topk --max-parallel 1
conda run -n zacks python scripts/analyze_stage3_ood.py
```

Inspect:

- `outputs/stage3/ood/*/paired_episode_metrics.csv`;
- `outputs/stage3/ood/*/comparison_summary.json`;
- `outputs/stage3/ood_summary.json`.

The launcher skips a complete OOD directory and refuses to reuse an incomplete
one.

## 9. Reproduce performance and sparsity results

Run one representative inference benchmark per architecture:

```bash
conda run -n zacks python scripts/run_stage3_performance.py \
  --iterations 200
```

Run the frozen-weight reachability top-k intervention at
`k = 1, 2, 4, 8, full`, then aggregate and plot it:

```bash
conda run -n zacks python scripts/run_stage3_sparsity.py \
  --iterations 200
conda run -n zacks python scripts/analyze_stage3_sparsity.py
```

These commands produce:

- `outputs/stage3/performance/*.json`;
- `outputs/stage3/sparsity/sparsity_summary.json`;
- `reports/stage3_sparsity_study.png`.

Latency and memory measurements are hardware-specific. Mission statistics
should remain reproducible; runtime values should be reported with the actual
hardware and software inventory.

## 10. Hash and archive the reproduced experiment

After all training and evaluation outputs are final:

```bash
conda run -n zacks python scripts/archive_stage3.py
sha256sum -c reports/stage3_archive.sha256
```

This writes:

- `reports/stage3_checkpoint_hashes.sha256`;
- `reports/stage3_archive.sha256`;
- `artifacts/stage3_reproducibility.tar.gz`.

The archive script overwrites that archive and its hash report, so run it only
when the reproduction tree is final.

## 11. Regenerate tables, graphs, and manuscript

The paper builder is read-only with respect to training and evaluation. It
uses only the frozen outputs created above:

```bash
conda run -n zacks python scripts/paper/build_all_paper_artifacts.py \
  --repository-root . \
  --paper-dir paper \
  --strict
```

It regenerates the source inventory, number provenance, tables, and figures,
including:

- `paper/tables/primary_results.tex`;
- `paper/tables/per_seed_statistics.tex`;
- `paper/tables/ood_results.tex`;
- `paper/tables/ablation_results.tex`;
- `paper/tables/runtime_results.tex`;
- `paper/figures/primary_interception.pdf`;
- `paper/figures/mission_safety_tradeoff.pdf`;
- `paper/figures/ood_generalization.pdf`;
- `paper/figures/seed_stability.pdf`;
- `paper/figures/runtime_comparison.pdf`;
- `paper/figures/negative_results.pdf`;
- `paper/generated/paper_numbers.json`;
- `paper/generated/provenance_manifest.csv`.

Compile the manuscript twice so cross-references settle:

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
cd ..
```

The final document is `paper/manuscript.pdf`.

Validate every manuscript claim against its recorded raw source:

```bash
conda run -n zacks python scripts/paper/validate_paper_numbers.py \
  --manuscript paper/manuscript.tex \
  --numbers paper/generated/paper_numbers.json \
  --manifest paper/generated/source_manifest.json \
  --output paper/generated/validation_report.md \
  --strict

conda run -n zacks pytest -q
conda run -n zacks ruff check .
conda run -n zacks ruff format --check .
conda run -n zacks mypy src
```

The strict validator must report `PASS`. Also inspect the LaTeX log:

```bash
rg -n "Undefined|overfull|multiply defined|Citation.*undefined|Reference.*undefined" \
  paper/manuscript.log
```

No output is expected.

## 12. Safe parallelism

The reference commands use one training or evaluation process at a time. On a
multi-GPU host, `--max-parallel N` bounds the number of simultaneous jobs, but
the launchers do not assign a different GPU automatically. Set
`CUDA_VISIBLE_DEVICES` deliberately per process or keep `N=1`. Concurrent
jobs sharing one GPU can change runtime, exhaust memory, and complicate
diagnosis even when seeded learning remains deterministic.

## 13. Resume and failure recovery

Training run names are immutable by default.

- To resume an interrupted run exactly, rerun its original command with
  `--resume runs/RUN/checkpoints/latest.pt`.
- Do not combine `--resume` with `--initialize-from`; initialization starts a
  new curriculum phase, whereas resume continues the same run.
- If a guarded matrix reports an incomplete directory, preserve or move that
  directory for diagnosis before restarting. Do not silently merge logs from
  two attempts.
- Evaluation output directories have no resume mode. Preserve an incomplete
  directory for diagnosis, then rerun into a clean destination.
- Avoid `--overwrite` unless the exact target has been reviewed and replacing
  it is intentional.

For a quick paper-only rebuild from already-frozen outputs, skip all training
and evaluation and follow [`paper/README.md`](paper/README.md).
