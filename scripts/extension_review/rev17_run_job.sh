#!/usr/bin/env bash
# Run one training job line: NAME TOTAL_STEPS LEARNING_CFG ENV_CFG [PARENT_CKPT]
# Skips jobs whose final step checkpoint exists; restarts partial runs from scratch.
set -u
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:.
read -r NAME TOTAL LCFG ECFG PARENT <<< "$*"
LOG=results/extension_review/rev17_training_logs; mkdir -p "$LOG"
if [ -f "runs/$NAME/checkpoints/step_${TOTAL}.pt" ]; then echo "SKIP $NAME"; exit 0; fi
EXTRA=(); [ -d "runs/$NAME" ] && EXTRA+=(--overwrite)
if [ -n "${PARENT:-}" ]; then EXTRA+=(--initialize-from "$PARENT" --transfer-mode actor_and_critic); fi
SEED=${NAME##*seed}
start=$(date +%s)
python -m uav_swarm_defense.cli.train --learning-config "$LCFG" --env-config "$ECFG" --run-name "$NAME" \
  --seed "$SEED" --total-steps "$TOTAL" --device cuda "${EXTRA[@]}" > "$LOG/$NAME.log" 2>&1
rc=$?
echo "$(date -Is) $NAME rc=$rc $(( $(date +%s) - start ))s" >> "$LOG/_completed.txt"
exit $rc
