#!/usr/bin/env bash
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:.
L=results/extension_review/rev18/eval_logs; mkdir -p $L
EXTRA="sealed:rev18_hp_casec_lr3e4_ent003_500k:0,1,2 sealed:stage3_casec_inspired_final:0,1,2 sealed:stage3_magat_inspired_final:0,1,2"
for i in $(seq 0 7); do python scripts/extension_review/run_rev18_evals.py --device cuda --shard $i/8 --extra $EXTRA > $L/shard_$i.log 2>&1 & done
wait; echo EVAL_DONE; grep -L "ALL DONE" $L/shard_*.log
