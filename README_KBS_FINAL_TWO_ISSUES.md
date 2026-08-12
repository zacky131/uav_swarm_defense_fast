# Reproducing the final two KBS experiments

These commands resolve only the frozen `k=1` OOD matrix and the `k=1` strict-local ablation. They
run in the foreground, never use background-process helpers, and write new experiment data only
under `outputs/kbs_final_two_issues/` and new run directories named
`runs/kbs_strict_local_k1_*`. Complete units are verified and skipped; incomplete run directories
are refused rather than overwritten.

Start in the repository:

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
```

## 1. Check out the experiment branch

The branch has already been created by Codex:

```bash
git switch kbs-final-two-issues
```

## 2. Run the read-only/status audit

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.freeze_final_two_issues audit
```

Review it:

```bash
sed -n '1,260p' reports/kbs_final_two_issues_audit.md
```

## 3. Run tests and static checks

```bash
conda run --no-capture-output -n zacks pytest -q
```

```bash
conda run --no-capture-output -n zacks ruff check .
```

```bash
conda run --no-capture-output -n zacks ruff format --check .
```

```bash
conda run --no-capture-output -n zacks env MYPYPATH="$PWD/src" mypy src scripts/kbs --ignore-missing-imports
```

## 4. Freeze the five existing k=1 checkpoints for OOD evaluation

This hashes the checkpoints, learning configuration, OOD seed manifest, and all eight OOD configs.
It does not train or evaluate anything.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.freeze_final_two_issues k1-ood
```

```bash
sed -n '1,260p' reports/kbs_k1_ood_freeze.md
```

Commit the protocol files before first OOD access if they are not already committed:

```bash
git add configs/kbs_strict_local_k1.yaml configs/kbs/strict_local_bridge.yaml configs/kbs/strict_local_final.yaml scripts/kbs/final_two_issues_common.py scripts/kbs/freeze_final_two_issues.py scripts/kbs/evaluate_k1_ood.py scripts/kbs/train_strict_local.py scripts/kbs/evaluate_strict_local.py scripts/kbs/generate_final_two_issues_artifacts.py scripts/paper/register_kbs_artifacts.py paper/manuscript_rev1.tex tests/test_kbs_final_two_issues.py reports/kbs_k1_ood_freeze.md reports/kbs_k1_ood_freeze.json reports/kbs_final_two_issues_audit.md README_KBS_FINAL_TWO_ISSUES.md
```

```bash
git commit -m "Add frozen final KBS robustness protocols"
```

## 5. Evaluate frozen k=1 on all eight OOD conditions

This is a long, resume-safe evaluation-only command. It reuses the exact existing OOD seed manifest.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_k1_ood --device cuda
```

## 6. Summarize k=1 OOD

This fails rather than reporting a partial matrix.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_final_two_issues_artifacts k1-ood
```

```bash
sed -n '1,260p' reports/kbs_k1_ood_results.md
```

## 7. Verify and freeze strict-local feature removal

This confirms that the canonical and strict environments differ only in
`observation.strict_local_actor` and freezes all training and evaluation inputs.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.freeze_final_two_issues strict-local
```

```bash
sed -n '1,280p' reports/kbs_strict_local_feature_definition.md
```

```bash
sed -n '1,240p' reports/kbs_strict_local_protocol_freeze.md
```

Commit this freeze before full training if step 4 was committed earlier:

```bash
git add configs/kbs_strict_local_k1.yaml configs/kbs/strict_local_bridge.yaml configs/kbs/strict_local_final.yaml reports/kbs_strict_local_feature_definition.md reports/kbs_strict_local_protocol_freeze.md reports/kbs_strict_local_protocol_freeze.json
```

```bash
git commit -m "Freeze strict-local k1 ablation"
```

## 8. Run one short strict-local PPO smoke update

The smoke run is diagnostic only and is excluded from every result table.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_strict_local --seed 9911 --smoke
```

## 9. Train strict-local seed 0

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_strict_local --seed 0
```

## 10. Train strict-local seed 1

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_strict_local --seed 1
```

## 11. Train strict-local seed 2

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_strict_local --seed 2
```

## 12. Train strict-local seed 3

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_strict_local --seed 3
```

## 13. Train strict-local seed 4

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.train_strict_local --seed 4
```

Do not retrain or change the method after inspecting any common, 400-scenario, or OOD result.

## 14. Evaluate strict-local on the common 100-scenario test

The first evaluation command freezes the five selected checkpoints by SHA-256.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_strict_local common --device cuda
```

## 15. Evaluate strict-local on the precommitted 400-scenario bank

This bank was already accessed by earlier studies and is not described as newly researcher-blind.

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_strict_local confirmatory --device cuda
```

## 16. Evaluate strict-local on the exact OOD matrix

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.evaluate_strict_local ood --device cuda
```

## 17. Run the strict-local safety analysis

Safety, penetration, and control-effort fields are generated from the complete common and
400-scenario episode rows by the same deterministic command used below:

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_final_two_issues_artifacts strict-local
```

## 18. Compute paired training-seed statistics

```bash
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_final_two_issues_artifacts all
```

## 19. Generate final tables

The preceding `all` command creates synchronized CSV/Markdown/LaTeX tables. Verify them:

```bash
ls -l paper/tables/kbs_k1_ood_results.* paper/tables/kbs_strict_local_results.*
```

## 20. Generate final figures

```bash
ls -l paper/figures/kbs_k1_vs_k2_ood.* paper/figures/kbs_k1_ood_paired_differences.* paper/figures/kbs_strict_local_comparison.* paper/figures/kbs_strict_local_mission_safety.*
```

## 21. Update and validate the manuscript

The `all` generator writes result-dependent LaTeX fragments only after both matrices are complete.
`manuscript_rev1.tex` conditionally includes those fragments, so rebuilding the paper updates the
OOD, execution-information, discussion, limitations, and conclusion sections without replacing any
existing frozen result.

```bash
conda run --no-capture-output -n zacks python scripts/paper/build_all_paper_artifacts.py --repository-root . --paper-dir paper --manuscript manuscript_rev1.tex --strict
```

## 22. Compile the primary manuscript

```bash
cd paper
```

```bash
latexmk -pdf -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
```

```bash
rg -n "Warning|Overfull|undefined|multiply defined" manuscript_rev1.log || true
```

```bash
cd ..
```

The final primary PDF is `paper/manuscript_rev1.pdf`. Do not use the older `paper/manuscript.pdf`.
