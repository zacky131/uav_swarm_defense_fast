# KBS final strengthening workflow

Run every command from the repository root and in the foreground. Do not use `&`, `nohup`, or a background terminal. The untouched confirmatory manifest was committed before any rollout at commit `3431d86`; do not edit it or tune a method after reading confirmatory results.

```bash
cd /home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast
```

## 1. Select the strengthening branch

```bash
git switch kbs-final-strengthening
```

## 2. Review the repository audit

```bash
test -s reports/kbs_final_strengthening_audit.md && sed -n '1,240p' reports/kbs_final_strengthening_audit.md
```

## 3. Run tests and static checks

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" pytest -q
conda run --no-capture-output -n zacks ruff check src scripts tests
conda run --no-capture-output -n zacks mypy src
```

## 4. Recreate the frozen-method inventory

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.freeze_final_methods
```

This hashes all 35 selected learned checkpoints and their seven method configurations. Hungarian is a frozen scripted comparator.

## 5. Verify the committed untouched confirmatory manifest

```bash
test "$(python -c 'import json; p=json.load(open("configs/evaluation/kbs_confirmatory_test_seeds.json")); print(len(p), len(set(p)), min(p), max(p))')" = "400 400 910000 910399"
sha256sum configs/evaluation/kbs_confirmatory_test_seeds.json
git log -1 --oneline -- configs/evaluation/kbs_confirmatory_test_seeds.json reports/kbs_confirmatory_protocol.md
```

The required SHA-256 is:

```text
2ea15cc85f9c4387e4f0c1bbcec79eab406d21abafa5ea8da58e9cb9a19729f0
```

## 6. Run the untouched confirmatory evaluation once

This evaluates 35 learned checkpoints and Hungarian on 400 scenarios each. It is resume-safe and skips complete checkpoint units.

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.evaluate_confirmatory --device cuda
```

Do not change or retrain a frozen method after this command accesses the manifest.

## 7. Generate the execution-information audit

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.audit_execution_information
```

## 8. Compute OOD uncertainty and paired differences

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.generate_final_strengthening_artifacts --section ood
```

## 9. Characterize population/workload conditions

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.generate_final_strengthening_artifacts --section population
```

Historical episode telemetry contains observed peak active attackers but not time-averaged simultaneous attackers. The report marks the latter unavailable instead of substituting the peak.

## 10. Train `k=1`, seeds 0--4

Each command performs the 200,000-transition bridge and the 500,000-transition fixed-team phase sequentially.

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k1 --seed 0
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k1 --seed 1
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k1 --seed 2
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k1 --seed 3
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k1 --seed 4
```

## 11. Train `k=4`, seeds 0--4

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k4 --seed 0
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k4 --seed 1
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k4 --seed 2
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k4 --seed 3
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk k4 --seed 4
```

## 12. Train all-valid relations, seeds 0--4

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk all_valid --seed 0
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk all_valid --seed 1
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk all_valid --seed 2
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk all_valid --seed 3
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.train_topk all_valid --seed 4
```

The canonical `k=2` checkpoints are reused and must not be retrained.

## 13. Freeze and evaluate the top-k study

Evaluate the known common-test partition first. The command refuses to start unless all 15 new final checkpoints exist and records their hashes. Only then access the untouched confirmatory partition.

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.evaluate_topk common --device cuda
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.evaluate_topk confirmatory --device cuda
```

## 14. Run deep training-stability analysis

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.generate_final_strengthening_artifacts --section stability
```

## 15. Run mission-safety analysis

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python -m scripts.kbs.generate_final_strengthening_artifacts --section safety
```

## 16. Run computational/control-period analysis

The actor benchmarks already exist. Rebuild them only if a file is missing, then calculate utilization of the 0.2-s control period.

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.benchmark_relations
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.generate_final_strengthening_artifacts --section realtime
```

## 17. Generate synchronized tables

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.generate_artifacts
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m scripts.kbs.generate_final_strengthening_artifacts --section all
```

## 18. Generate figures

The preceding generators write both PNG and PDF figures. Verify the required outputs:

```bash
find paper/figures -maxdepth 1 -type f \( -name 'kbs_*.pdf' -o -name 'scenario-overview.png' \) -printf '%f\n' | sort
```

## 19. Validate the primary manuscript

`paper/manuscript_rev1.tex` is the sole primary source for this pass.

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" \
  python scripts/paper/validate_paper_numbers.py \
  --manuscript paper/manuscript_rev1.tex \
  --numbers paper/generated/paper_numbers.json \
  --manifest paper/generated/source_manifest.json \
  --output paper/generated/validation_report_rev1.md --strict
```

## 20. Compile `manuscript_rev1.tex`

```bash
cd paper
pdflatex -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
bibtex manuscript_rev1
pdflatex -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
pdflatex -interaction=nonstopmode -halt-on-error manuscript_rev1.tex
cd ..
```

Inspect unresolved references and layout warnings:

```bash
rg -n 'undefined|Citation|Reference|Overfull|Underfull' paper/manuscript_rev1.log
```

## Optional prepared strict-local ablation (do not run as part of the frozen study)

The information audit found simulator-global and mission-broadcast actor fields. Configurations are prepared in `configs/kbs/strict_local_*.yaml`, but no result is claimed. If a separate follow-up is approved, use the same five-seed two-phase structure and distinct run names. For example, seed 0 is:

```bash
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m uav_swarm_defense.cli.train \
  --learning-config configs/kbs/strict_local_distance.yaml \
  --env-config configs/kbs/strict_local_bridge.yaml \
  --run-name kbs_strict_local_bridge_seed0 --seed 0 --total-steps 200000 \
  --tensorboard --progress --plot-training
conda run --no-capture-output -n zacks env PYTHONPATH="$PWD/src" python -m uav_swarm_defense.cli.train \
  --learning-config configs/kbs/strict_local_distance.yaml \
  --env-config configs/kbs/strict_local_final.yaml \
  --run-name kbs_strict_local_final_seed0 --seed 0 --total-steps 500000 \
  --initialize-from runs/kbs_strict_local_bridge_seed0/checkpoints/best_mission.pt \
  --transfer-mode actor_and_critic --tensorboard --progress --plot-training
```
