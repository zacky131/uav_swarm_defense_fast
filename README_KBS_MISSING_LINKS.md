# KBS missing-links reproduction

This guide fills only the scientifically missing cells identified in
`reports/kbs_missing_links_audit.md`. Commands are sequential foreground jobs: keep the terminal
open, do not append `&`, and do not launch the next command until the current one exits. Existing
complete run directories are verified and skipped; ambiguous partial directories are refused rather
than overwritten.

All commands assume this repository and the `zacks` Conda environment:

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
```

## 1. Preflight

This is read-only. It verifies frozen file hashes, disjoint evaluation partitions, CUDA visibility,
and the state of all 15 required final checkpoints.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.preflight
```

## 2. Tests and static checks

```bash
conda run --no-capture-output -n zacks pytest -q
```

```bash
conda run --no-capture-output -n zacks ruff check .
```

```bash
conda run --no-capture-output -n zacks mypy src scripts/kbs
```

## 3. Audit and canonical protocol

Read the audit and frozen protocol before spending compute:

```bash
sed -n '1,260p' reports/kbs_missing_links_audit.md
```

```bash
sed -n '1,240p' configs/kbs_canonical_protocol.yaml
```

Optional smoke test (16 transitions, not evidence and not included in any table):

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_geometry_only --seed 9910 --smoke --overwrite-smoke
```

## 4. Curriculum-matched Flat + M2 control

Each command performs the 200,000-transition bridge and then transfers actor and critic weights into
the 500,000-transition final phase. Training progress is printed, TensorBoard events are written in
each run directory, and end-of-run PNG/PDF dashboards are generated.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition flat_m2 --seed 0
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition flat_m2 --seed 1
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition flat_m2 --seed 2
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition flat_m2 --seed 3
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition flat_m2 --seed 4
```

## 5. Distance without derived threat features + M2 ablation

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_geometry_only --seed 0
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_geometry_only --seed 1
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_geometry_only --seed 2
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_geometry_only --seed 3
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_geometry_only --seed 4
```

## 6. Missing actor--critic factorial cell: Distance + GraphCritic

The existing Flat + GraphCritic and Distance + M2 rows are reusable. The canonical Flat + M2 cell
is produced in step 4; these five commands produce the remaining Distance + GraphCritic cell.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_graph_critic --seed 0
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_graph_critic --seed 1
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_graph_critic --seed 2
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_graph_critic --seed 3
```

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_condition distance_graph_critic --seed 4
```

After steps 4--6 complete, evaluate all 15 new checkpoints on the same 100 common-test scenarios:

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_common --device cuda
```

## 7. MAGAT-inspired OOD evaluation

This reuses the five existing frozen checkpoints and evaluates them over all eight OOD conditions.
It is evaluation-only and resume-safe.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_learned_ood magat --device cuda
```

## 8. CASEC-inspired OOD evaluation

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_learned_ood casec --device cuda
```

## 9. Training-stability extraction

This reads existing CSV logs and never trains a policy:

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_artifacts
```

Review:

```bash
sed -n '1,260p' reports/kbs_training_stability_analysis.md
```

## 10. Controlled computational benchmark

Run on an otherwise idle machine. The script synchronizes CUDA around timed regions and records
batch sizes 1 and 4. It reuses compatible Distance/DeepSets measurements and measures MAGAT/CASEC.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.benchmark_relations --iterations 100
```

## 11. Statistics

The generator aggregates episodes within each training seed, then computes five-seed mean, sample
SD, and 10,000-resample percentile intervals. It never imputes absent cells.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_artifacts
```

```bash
sed -n '1,220p' reports/kbs_actor_critic_factorial.md
```

## 12. Table generation

Tables are part of the same deterministic generator:

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_artifacts
```

```bash
ls -1 paper/tables/kbs_*.{csv,md,tex}
```

## 13. Figure generation

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_artifacts
```

```bash
ls -1 paper/figures/kbs_*.{pdf,png}
```

## 14. Manuscript validation and compilation

First rebuild the traceable legacy paper artifacts and strictly validate all existing numeric claims:

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python scripts/paper/build_all_paper_artifacts.py --repository-root . --paper-dir paper --strict
```

Then compile LaTeX and bibliography in the foreground:

```bash
cd paper
```

```bash
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

```bash
bibtex manuscript
```

```bash
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

```bash
pdflatex -interaction=nonstopmode -halt-on-error manuscript.tex
```

```bash
rg -n "Warning|Overfull|Underfull|undefined" manuscript.log || true
```

```bash
cd ..
```

## TensorBoard

While a foreground training command is running, open a second terminal and point TensorBoard at the
repository-level run root:

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
conda run --no-capture-output -n zacks tensorboard --logdir runs --port 6006
```

Then open `http://localhost:6006`. If no dashboard is active, verify that the chosen run contains an
`events.out.tfevents.*` file and that the training process has completed at least one PPO update.
