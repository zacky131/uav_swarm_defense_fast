#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast"

cd "${PROJECT_DIR}"

echo "=================================================="
echo "1. Runtime"
echo "=================================================="

pwd
git status --short || true

conda run -n zacks python -c "
import platform
import numpy as np
import torch
import gymnasium
import pettingzoo
import uav_swarm_defense

print('Platform:', platform.platform())
print('Package:', uav_swarm_defense.__version__)
print('NumPy:', np.__version__)
print('PyTorch:', torch.__version__)
print('CUDA build:', torch.version.cuda)
print('CUDA available:', torch.cuda.is_available())
print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')
print('Gymnasium:', gymnasium.__version__)
print('PettingZoo:', pettingzoo.__version__)
"

echo "=================================================="
echo "2. Tests and quality"
echo "=================================================="

conda run -n zacks pytest -q
conda run -n zacks ruff check .
conda run -n zacks ruff format --check .
conda run -n zacks mypy src/uav_swarm_defense

echo "=================================================="
echo "3. Environment validation"
echo "=================================================="

conda run -n zacks python -m \
  uav_swarm_defense.cli.validate_env \
  --config configs/easy_debug.yaml

conda run -n zacks python -m \
  uav_swarm_defense.cli.validate_env \
  --config configs/stage2/easy_motion.yaml

echo "=================================================="
echo "4. Checkpoint inspection"
echo "=================================================="

conda run -n zacks python -m \
  uav_swarm_defense.cli.inspect_checkpoint \
  --checkpoint runs/ippo_smoke_seed42/checkpoints/best.pt

conda run -n zacks python -m \
  uav_swarm_defense.cli.inspect_checkpoint \
  --checkpoint runs/mappo_smoke_seed42/checkpoints/best.pt

echo "=================================================="
echo "5. Deterministic evaluation"
echo "=================================================="

rm -rf outputs/stage2_audit/ippo_repeat_1
rm -rf outputs/stage2_audit/ippo_repeat_2
rm -rf outputs/stage2_audit/mappo_repeat_1
rm -rf outputs/stage2_audit/mappo_repeat_2

mkdir -p outputs/stage2_audit

for repeat in 1 2
do
  conda run -n zacks python -m \
    uav_swarm_defense.cli.evaluate_checkpoint \
    --checkpoint runs/ippo_smoke_seed42/checkpoints/best.pt \
    --env-config configs/stage2/easy_motion.yaml \
    --episodes 20 \
    --seed-file configs/evaluation/easy_seeds.json \
    --output "outputs/stage2_audit/ippo_repeat_${repeat}"

  conda run -n zacks python -m \
    uav_swarm_defense.cli.evaluate_checkpoint \
    --checkpoint runs/mappo_smoke_seed42/checkpoints/best.pt \
    --env-config configs/stage2/easy_motion.yaml \
    --episodes 20 \
    --seed-file configs/evaluation/easy_seeds.json \
    --output "outputs/stage2_audit/mappo_repeat_${repeat}"
done

echo "IPPO repeat comparison:"
diff -ru \
  outputs/stage2_audit/ippo_repeat_1 \
  outputs/stage2_audit/ippo_repeat_2 || true

echo "MAPPO repeat comparison:"
diff -ru \
  outputs/stage2_audit/mappo_repeat_1 \
  outputs/stage2_audit/mappo_repeat_2 || true

echo "=================================================="
echo "6. Paired comparison"
echo "=================================================="

rm -rf outputs/stage2_audit/paired_comparison

conda run -n zacks python -m \
  uav_swarm_defense.cli.compare_algorithms \
  --env-config configs/stage2/easy_motion.yaml \
  --seed-file configs/evaluation/easy_seeds.json \
  --heuristics \
    random \
    nearest_attacker \
    earliest_penetration \
    reachability_greedy \
    assignment_policy \
  --checkpoints \
    runs/ippo_smoke_seed42/checkpoints/best.pt \
    runs/mappo_smoke_seed42/checkpoints/best.pt \
  --output outputs/stage2_audit/paired_comparison

echo "=================================================="
echo "7. Reproducibility snapshots"
echo "=================================================="

conda list > reports/stage2_conda_list.txt
conda run -n zacks pip freeze > reports/stage2_pip_freeze.txt

find src configs tests reports \
  -type f \
  ! -path "*/__pycache__/*" \
  ! -name "*.pyc" \
  -print0 \
  | sort -z \
  | xargs -0 sha256sum \
  > reports/stage2_file_hashes.sha256

echo "=================================================="
echo "Stage 2.5 audit completed"
echo "=================================================="
echo "Review:"
echo "  reports/stage2_implementation_report.md"
echo "  reports/stage2_performance_benchmark.md"
echo "  outputs/stage2_audit/"
echo "  reports/stage2_file_hashes.sha256"
