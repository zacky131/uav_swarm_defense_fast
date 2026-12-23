#!/usr/bin/env bash
# Workstream B1 (R3-3): Capacity-matched Filtered MLP k=1 (70,339 actor params vs 70,164 DRG-MARL)
# 5 seeds (0..4): 200k bridge -> 500k fixed-team -> sealed (1,000), common (100), bank (400) eval.
set -euo pipefail
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:.

LOG=results/revision_1/workstream_b/logs
EVAL_OUT=results/revision_1/workstream_b/filtered_mlp_70k_eval
mkdir -p "$LOG" "$EVAL_OUT"

CFG=configs/revision_1/filtered_mlp_k1_matched70k.yaml
BRIDGE_ENV=configs/stage2/fixed_layout_mixed_curriculum.yaml
FINAL_ENV=configs/stage2/fixed_team_multi_wave.yaml

echo "$(date -Is) [B1] Starting 5 parallel bridge runs (200k each)..."
pids=()
for s in 0 1 2 3 4; do
  NAME="r1_filtered_mlp70k_k1_bridge_seed${s}"
  if [ ! -f "runs/${NAME}/checkpoints/step_200000.pt" ]; then
    python -m uav_swarm_defense.cli.train --learning-config "$CFG" --env-config "$BRIDGE_ENV" \
      --run-name "$NAME" --seed "$s" --total-steps 200000 --device cuda --overwrite \
      > "$LOG/${NAME}.log" 2>&1 &
    pids+=($!)
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$(date -Is) [B1] All 5 bridge runs completed!"

echo "$(date -Is) [B1] Starting 5 parallel final 500k runs..."
pids=()
for s in 0 1 2 3 4; do
  BNAME="r1_filtered_mlp70k_k1_bridge_seed${s}"
  FNAME="r1_filtered_mlp70k_k1_final_seed${s}"
  if [ ! -f "runs/${FNAME}/checkpoints/step_500000.pt" ]; then
    python -m uav_swarm_defense.cli.train --learning-config "$CFG" --env-config "$FINAL_ENV" \
      --run-name "$FNAME" --seed "$s" --total-steps 500000 --device cuda --overwrite \
      --initialize-from "runs/${BNAME}/checkpoints/best_mission.pt" --transfer-mode actor_and_critic \
      > "$LOG/${FNAME}.log" 2>&1 &
    pids+=($!)
  fi
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$(date -Is) [B1] All 5 final 500k runs completed! Starting sealed + common evaluations..."

pids=()
for s in 0 1 2 3 4; do
  FNAME="r1_filtered_mlp70k_k1_final_seed${s}"
  CKPT="runs/${FNAME}/checkpoints/best_constrained.pt"
  (
    python -m uav_swarm_defense.cli.evaluate_checkpoint --checkpoint "$CKPT" --env-config "$FINAL_ENV" \
      --seed-file paper/reproducibility/sealed_eval_manifest/scenarios.json \
      --output "$EVAL_OUT/sealed_${FNAME}" --device cpu > "$LOG/eval_sealed_${FNAME}.log" 2>&1
    python -m uav_swarm_defense.cli.evaluate_checkpoint --checkpoint "$CKPT" --env-config "$FINAL_ENV" \
      --seed-file configs/evaluation/fixed_team_test_seeds.json \
      --output "$EVAL_OUT/common_${FNAME}" --device cpu > "$LOG/eval_common_${FNAME}.log" 2>&1
  ) &
  pids+=($!)
done
for pid in "${pids[@]}"; do wait "$pid"; done
echo "$(date -Is) [B1] DONE! All evaluations saved to $EVAL_OUT"
