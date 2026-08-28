#!/usr/bin/env bash
set -euo pipefail

gate="reports/stage4b_release_gate.json"
if [[ ! -s "${gate}" ]]; then
  echo "Stage 4B scientific gate is closed; missing generated gate ${gate}" >&2
  exit 1
fi
conda run -n zacks python -c \
  'import json,sys; gate=json.load(open(sys.argv[1])); ok=gate["proceed_to_sealed"] and gate["proceed_to_stage4b_ood"]; sys.exit(0 if ok else "Stage 4B scientific gate is closed; refusing remaining primary/sealed/OOD runs")' \
  "${gate}"

for seed in 3 4; do
  conda run -n zacks python -m \
    uav_swarm_defense.cli.train_target_conditioned_low_level \
    --base-checkpoint "runs/stage4_da_penalty_low_final_seed${seed}/checkpoints/best_mission.pt" \
    --env-config configs/stage4b/hungarian_teacher_curriculum.yaml \
    --learning-config configs/learning/stage4b_low_level_teacher.yaml \
    --teacher-config configs/hierarchy/hungarian_teacher.yaml \
    --seed-file configs/evaluation/stage4b_development_seeds.json \
    --run-name "stage4b_low_level_teacher_seed${seed}" \
    --seed "${seed}" \
    --device auto

  conda run -n zacks python -m \
    uav_swarm_defense.cli.train_target_bc \
    --dataset artifacts/stage4b_assignment_dataset \
    --config configs/learning/stage4b_target_bc.yaml \
    --run-name "stage4b_target_bc_seed${seed}" \
    --seed "${seed}" \
    --device auto

  conda run -n zacks python -m \
    uav_swarm_defense.cli.train_hierarchical_target \
    --learning-config configs/learning/stage4b_target_ppo.yaml \
    --env-config configs/stage4b/hungarian_teacher_curriculum.yaml \
    --low-level-checkpoint "runs/stage4b_low_level_teacher_seed${seed}/checkpoints/best_mission.pt" \
    --target-checkpoint "runs/stage4b_target_bc_seed${seed}/checkpoints/best.pt" \
    --run-name "stage4b_target_ppo_seed${seed}" \
    --seed "${seed}" \
    --freeze-low-level \
    --device auto
done

for seed in 1 2; do
  conda run -n zacks python -m \
    uav_swarm_defense.cli.train_hierarchical_target \
    --learning-config configs/learning/stage4b_joint_finetune.yaml \
    --env-config configs/stage4b/hungarian_teacher_curriculum.yaml \
    --initialize-from "runs/stage4b_target_ppo_seed${seed}/checkpoints/best_mission.pt" \
    --run-name "stage4b_joint_ratio010_seed${seed}" \
    --seed "${seed}" \
    --low-level-lr-ratio 0.10 \
    --device auto
done

echo "Primary training is complete. Freeze checkpoint hashes before opening sealed/OOD seeds."
