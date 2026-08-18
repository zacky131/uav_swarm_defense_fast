# Reproducing the final KBS mechanism ablations

This bounded workflow runs only the frozen random-`k=1` and untyped/shared-message `k=1` controls. It reuses canonical checkpoints and never retrains an existing method. Every command runs in the foreground. Complete units are verified and skipped; incomplete run or evaluation directories are refused.

Start in the repository:

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
```

## 1. Inspect Git status and current commit

```bash
git status --short
git branch --show-current
git log -1 --oneline
```

## 2. Switch to the mechanism-ablation branch

```bash
git switch kbs-final-mechanism-ablations
```

## 3. Run the read-only audit

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.freeze_final_mechanism_ablations audit
```

## 4. Run all tests and static checks

```bash
conda run --no-capture-output -n zacks pytest -q
conda run --no-capture-output -n zacks ruff check .
conda run --no-capture-output -n zacks ruff format --check .
conda run --no-capture-output -n zacks env MYPYPATH="$PWD/src" mypy src scripts/kbs --ignore-missing-imports
```

## 5. Freeze both mechanism definitions

This hashes the two configurations, implementation, canonical references, curricula, validation seeds, common test, and precommitted bank. It performs no training or evaluation.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.freeze_final_mechanism_ablations protocol
sed -n '1,280p' reports/kbs_final_mechanism_ablations_freeze.md
```

## 6. Commit the protocol freeze before long training

```bash
git add configs/kbs_random_k1.yaml configs/kbs_untyped_k1.yaml \
  src/uav_swarm_defense/learning/config.py src/uav_swarm_defense/cli/train.py \
  src/uav_swarm_defense/graph_learning/checkpoint_schema.py \
  src/uav_swarm_defense/graph_learning/local_edges.py \
  src/uav_swarm_defense/networks/actor_factory.py \
  src/uav_swarm_defense/networks/graph_blocks.py \
  src/uav_swarm_defense/networks/relation_actor.py \
  scripts/kbs/final_mechanism_ablations_common.py \
  scripts/kbs/freeze_final_mechanism_ablations.py \
  scripts/kbs/train_final_mechanism_ablation.py \
  scripts/kbs/evaluate_final_mechanism_ablation.py \
  scripts/kbs/generate_final_mechanism_artifacts.py \
  scripts/kbs/generate_same_scenario_figure.py \
  tests/test_kbs_final_mechanism_ablations.py \
  reports/kbs_final_mechanism_ablations_audit.md \
  reports/kbs_final_mechanism_ablations_freeze.md \
  reports/kbs_final_mechanism_ablations_freeze.json \
  README_KBS_FINAL_MECHANISM_ABLATIONS.md
git commit -m "Freeze final KBS mechanism ablations"
```

## 7. Run the random-k1 smoke test

Diagnostic seed 9911 runs one short PPO update and never enters paper results.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation random_k1 --seed 9911 --smoke
```

## 8. Train random-k1 seed 0 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation random_k1 --seed 0
```

## 9. Train random-k1 seed 1 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation random_k1 --seed 1
```

## 10. Train random-k1 seed 2 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation random_k1 --seed 2
```

## 11. Train random-k1 seed 3 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation random_k1 --seed 3
```

## 12. Train random-k1 seed 4 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation random_k1 --seed 4
```

## 13. Run the shared-message k1 smoke test

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation untyped_k1 --seed 9911 --smoke
```

## 14. Train shared-message k1 seed 0 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation untyped_k1 --seed 0
```

## 15. Train shared-message k1 seed 1 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation untyped_k1 --seed 1
```

## 16. Train shared-message k1 seed 2 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation untyped_k1 --seed 2
```

## 17. Train shared-message k1 seed 3 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation untyped_k1 --seed 3
```

## 18. Train shared-message k1 seed 4 — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_final_mechanism_ablation untyped_k1 --seed 4
```

Do not change either method after full training or evaluation starts.

## 19. Freeze all ten selected checkpoints

This uses only validation-selected `best_mission.pt` files and records validation scores, feasibility, steps, parameter counts, and SHA-256 values.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.freeze_final_mechanism_ablations checkpoints
sed -n '1,260p' reports/kbs_final_mechanism_selected_checkpoints.md
git add reports/kbs_final_mechanism_selected_checkpoints.md reports/kbs_final_mechanism_selected_checkpoints.json
git commit -m "Freeze mechanism-ablation checkpoints"
```

## 20. Evaluate random-k1 on the common test — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_final_mechanism_ablation random_k1 common --device cuda
```

## 21. Evaluate random-k1 on the precommitted bank — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_final_mechanism_ablation random_k1 bank --device cuda
```

## 22. Evaluate shared-message k1 on the common test — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_final_mechanism_ablation untyped_k1 common --device cuda
```

## 23. Evaluate shared-message k1 on the precommitted bank — long foreground job

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_final_mechanism_ablation untyped_k1 bank --device cuda
```

## 24. Compute paired training-seed statistics

This fails unless all required evaluation units are complete.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_final_mechanism_artifacts statistics
```

## 25. Verify final Table 7 inputs

Table 7 is deliberately gated until the qualitative figure exists, so the table and manuscript are updated atomically in step 29.

```bash
ls -l reports/kbs_random_k1_results.* reports/kbs_untyped_k1_results.* reports/kbs_final_mechanism_statistics.*
```

## 26. Select the qualitative scenario objectively

This reads only existing scalar outcomes and freezes the scenario before trajectory inspection.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_same_scenario_figure select
```

## 27. Generate same-scenario trajectory and edge logs

This runs one frozen episode per canonical policy and trains nothing.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_same_scenario_figure log --device cuda
```

## 28. Generate the qualitative PNG and PDF

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_same_scenario_figure figure
```

## 29. Generate Table 7 and update/register manuscript artifacts

This result-dependent update refuses partial evidence.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_final_mechanism_artifacts finalize
```

## 30. Run strict paper-artifact validation

```bash
conda run --no-capture-output -n zacks python scripts/paper/build_all_paper_artifacts.py \
  --repository-root . --paper-dir paper --manuscript manuscript_rev1.tex --strict
```

## 31. Compile `manuscript_rev1.tex`

```bash
cd paper
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
cd ..
```

## 32. Inspect LaTeX warnings

```bash
rg -n "Warning|Overfull|undefined|multiply defined" paper/manuscript_rev1.log || true
```

New data live only under `outputs/kbs_final_mechanism_ablations/` and `runs/kbs_random_k1_*` or `runs/kbs_untyped_k1_*`. Do not overwrite earlier KBS outputs, tune after evaluation, or describe the bank as newly researcher-blind.
