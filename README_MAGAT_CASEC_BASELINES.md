# MAGAT- and CASEC-inspired Stage 3 baselines

These are continuous-control PPO adaptations inspired by MAGAT and CASEC, not exact reproductions of their original discrete-action formulations. They reuse the frozen Stage 3 four-defender curriculum, M2 team-value critic, PPO settings, validation rule, and frozen common-test scenarios. Only the actor relation mechanism changes.

Run every command from the repository root. Commands are foreground processes; no command uses a background job.

## 1. Branch and environment

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
git switch journal-baselines-magat-casec
conda run --no-capture-output -n zacks python -m pip install -e '.[dev]'
```

The frozen `stage3-v0.3.0` tag is not moved.

## 2. Validation before training

Run the existing suite, then the targeted tests:

```bash
conda run --no-capture-output -n zacks pytest -q
conda run --no-capture-output -n zacks pytest -q \
  tests/test_magat_relation_actor.py \
  tests/test_casec_sparse_relation_actor.py
conda run --no-capture-output -n zacks ruff format --check \
  src/uav_swarm_defense/algorithms/ippo.py \
  src/uav_swarm_defense/cli/train.py \
  src/uav_swarm_defense/graph_learning/checkpoint_schema.py \
  src/uav_swarm_defense/learning/config.py \
  src/uav_swarm_defense/networks/actor_factory.py \
  src/uav_swarm_defense/networks/encoded_actor.py \
  src/uav_swarm_defense/networks/{magat_relation_actor,casec_sparse_relation_actor,relation_attention,pairwise_action_proxy}.py \
  scripts/{train,evaluate,summarize,plot}_magat_casec_*.py \
  tests/test_{magat_relation_actor,casec_sparse_relation_actor}.py
conda run --no-capture-output -n zacks ruff check .
conda run --no-capture-output -n zacks mypy src
```

Run one-update smoke tests. `--overwrite-smoke` replaces only the named smoke directory and never a full run:

```bash
conda run --no-capture-output -n zacks \
  python scripts/train_magat_casec_baselines.py magat \
  --seed 9000 --smoke --overwrite-smoke

conda run --no-capture-output -n zacks \
  python scripts/train_magat_casec_baselines.py casec \
  --seed 9001 --smoke --overwrite-smoke
```

TensorBoard smoke logs are under `runs/smoke_*_inspired_seed*/tensorboard`. View them with:

```bash
conda run --no-capture-output -n zacks tensorboard \
  --logdir runs --port 6006
```

## 3. Full MAGAT-inspired training, seeds 0–4

Each command sequentially runs the 200,000-transition bridge and the 500,000-transition fixed-team phase for one seed. It refuses non-empty incomplete run directories instead of overwriting them.

```bash
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py magat --seed 0
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py magat --seed 1
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py magat --seed 2
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py magat --seed 3
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py magat --seed 4
```

## 4. Full CASEC-inspired training, seeds 0–4

```bash
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py casec --seed 0
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py casec --seed 1
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py casec --seed 2
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py casec --seed 3
conda run --no-capture-output -n zacks python scripts/train_magat_casec_baselines.py casec --seed 4
```

Training CSVs, TensorBoard events, checkpoints, manifests, and end-of-run PNG/PDF dashboards are written per seed under `runs/stage3_{magat,casec}_inspired_{phaseb,final}_seedN/`.

## 5. Evaluate only the ten new checkpoints

This resumable foreground evaluator never reruns an old baseline:

```bash
conda run --no-capture-output -n zacks \
  python scripts/evaluate_magat_casec_baselines.py --device cuda
```

Per-seed 100-episode metrics and fixed-episode relation diagnostics are written under `outputs/stage3/magat_casec_extension/`.

## 6. Statistics and Table 15 extension

```bash
conda run --no-capture-output -n zacks \
  python scripts/summarize_magat_casec_results.py
```

This reads the existing generated Table 15 CSV, verifies neither new row is already present, leaves the source unchanged, and writes a copied table with exactly two appended rows. CSV, LaTeX, Markdown, and PNG outputs are under `reports/magat_casec_comparison/`. The focused table contains DeepSets, Reachability top-k, MAGAT-inspired PPO, CASEC-inspired sparse PPO, and Distance Relation.

## 7. Figures

```bash
conda run --no-capture-output -n zacks \
  python scripts/plot_magat_casec_results.py
```

PNG and PDF figures are written to `reports/magat_casec_comparison/figures/`: seed points with 95% intervals, mission–collision trade-off, parameter/latency comparison, attention weights, selected CASEC edges, and CASEC/distance overlap.

## 8. Compile the manuscript

The manuscript conditionally includes the focused generated table when it exists:

```bash
cd paper
conda run --no-capture-output -n zacks latexmk -pdf -interaction=nonstopmode manuscript.tex
cd ..
```

Do not use the frozen common-test results to tune the actor, auxiliary coefficient, or checkpoint. Do not rerun Random, Flat IPPO, M1/M2 MAPPO, DeepSets, any existing relation actor, or either graph-critic method.
