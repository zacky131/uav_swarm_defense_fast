#!/usr/bin/env bash
# Evaluate rev17-trained models (selected checkpoints) on GPU. Args: BATCH ONLY_FILTER SHARDS
set -u
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:.
L=results/extension_review/rev17/logs; S=scripts/extension_review/run_rev17_frozen_evals.py
for i in $(seq 0 $(($3-1))); do python $S $1 --only "$2" --device cuda --shard $i/$3 > $L/${1}_${2//\//_}_$i.log 2>&1 & done
wait; echo "EVAL DONE $1 $2"; grep -L "ALL BATCHES COMPLETE" $L/${1}_${2//\//_}_*.log
