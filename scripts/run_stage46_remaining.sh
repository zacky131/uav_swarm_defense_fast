#!/usr/bin/env bash
set -euo pipefail

for seed in 1 2 3 4; do
  output="outputs/stage4/variable_resources_ood_seed${seed}"
  receipt="reports/stage46_ood_access_seed${seed}.json"
  if [[ -e "${output}" || -e "${receipt}" ]]; then
    echo "Refusing to overwrite Stage 4.6 seed ${seed}"
    exit 1
  fi
done

pids=()
for seed in 1 2 3 4; do
  output="outputs/stage4/variable_resources_ood_seed${seed}"
  receipt="reports/stage46_ood_access_seed${seed}.json"
  conda run -n zacks python -m \
    uav_swarm_defense.cli.evaluate_variable_resources \
    --checkpoint "runs/stage4_da_penalty_low_final_seed${seed}/checkpoints/best_mission.pt" \
    --base-env-config configs/stage2/stage4_penalty_low.yaml \
    --resource-config configs/experiments/stage46_variable_resources.json \
    --seed-file configs/evaluation/stage4_ood_test_seeds.json \
    --architecture-freeze reports/stage4_architecture_freeze.json \
    --output "${output}" \
    --receipt "${receipt}" \
    --device auto &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "${pid}"; then
    status=1
  fi
done
exit "${status}"
