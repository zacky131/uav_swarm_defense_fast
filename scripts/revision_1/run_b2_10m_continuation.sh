#!/usr/bin/env bash
# Workstream B2 (R5-1): 10M Continuation of Failed 5M Primary-Task Seeds (max 5 concurrent jobs)
# Continues ALL 6 stationary collapses + 4 representative active-incomplete runs (5M -> 10M)
# using the exact continuation protocol of Section 5.11 (restart LR schedule from step_5000000.pt).
set -euo pipefail
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:.

LOG=results/revision_1/workstream_b/logs
EVAL_OUT=results/revision_1/workstream_b/cont10m_eval
mkdir -p "$LOG" "$EVAL_OUT"

FINAL_ENV=configs/stage2/fixed_team_multi_wave.yaml
K4_CFG=configs/extension_review/long/k4_5m.yaml
ALL_CFG=configs/extension_review/long/all_5m.yaml

JOBS=(
  "r1_cont10m_k4_stat_seed1 1 $K4_CFG runs/ext_long_k4_5m_seed1/checkpoints/step_5000000.pt"
  "r1_cont10m_k4_stat_seed3 3 $K4_CFG runs/ext_long_k4_5m_seed3/checkpoints/step_5000000.pt"
  "r1_cont10m_k4_stat_seed5 5 $K4_CFG runs/rev18_mean_k4_5m_seed5/checkpoints/step_5000000.pt"
  "r1_cont10m_k4_act_seed8 8 $K4_CFG runs/rev18_mean_k4_5m_seed8/checkpoints/step_5000000.pt"
  "r1_cont10m_k4_act_seed16 16 $K4_CFG runs/rev18_mean_k4_5m_seed16/checkpoints/step_5000000.pt"
  "r1_cont10m_all_stat_seed5 5 $ALL_CFG runs/rev18_mean_all_5m_seed5/checkpoints/step_5000000.pt"
  "r1_cont10m_all_stat_seed12 12 $ALL_CFG runs/rev18_mean_all_5m_seed12/checkpoints/step_5000000.pt"
  "r1_cont10m_all_stat_seed18 18 $ALL_CFG runs/rev18_mean_all_5m_seed18/checkpoints/step_5000000.pt"
  "r1_cont10m_all_act_seed4 4 $ALL_CFG runs/ext_long_all_5m_seed4/checkpoints/step_5000000.pt"
  "r1_cont10m_all_act_seed16 16 $ALL_CFG runs/rev18_mean_all_5m_seed16/checkpoints/step_5000000.pt"
)

run_one() {
  local NAME=$1 SEED=$2 CFG=$3 PARENT=$4
  if [ ! -f "runs/${NAME}/checkpoints/step_5000000.pt" ]; then
    echo "$(date -Is) [B2] START $NAME"
    python -m uav_swarm_defense.cli.train --learning-config "$CFG" --env-config "$FINAL_ENV" \
      --run-name "$NAME" --seed "$SEED" --total-steps 5000000 --device cuda --overwrite \
      --initialize-from "$PARENT" --transfer-mode actor_and_critic \
      > "$LOG/${NAME}.log" 2>&1
    echo "$(date -Is) [B2] TRAIN DONE $NAME"
  fi
  local CKPT="runs/${NAME}/checkpoints/best_constrained.pt"
  if [ ! -f "$EVAL_OUT/sealed_${NAME}/aggregate_metrics.json" ]; then
    python -m uav_swarm_defense.cli.evaluate_checkpoint --checkpoint "$CKPT" --env-config "$FINAL_ENV" \
      --seed-file paper/reproducibility/sealed_eval_manifest/scenarios.json \
      --output "$EVAL_OUT/sealed_${NAME}" --device cpu > "$LOG/eval_${NAME}.log" 2>&1
    echo "$(date -Is) [B2] EVAL DONE $NAME"
  fi
}

echo "$(date -Is) [B2] Running 10 continuation jobs (5 concurrent)..."
active=0
for job in "${JOBS[@]}"; do
  read -r NAME SEED CFG PARENT <<< "$job"
  run_one "$NAME" "$SEED" "$CFG" "$PARENT" &
  active=$((active + 1))
  if [ "$active" -ge 5 ]; then
    wait -n
    active=$((active - 1))
  fi
done
wait
echo "$(date -Is) [B2] ALL 10 CONTINUATION RUNS & SEALED EVALS DONE!"
