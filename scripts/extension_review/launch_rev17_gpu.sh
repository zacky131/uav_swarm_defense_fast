#!/usr/bin/env bash
# Launch all rev17 learned-policy frozen evaluations on the GPU (no training).
set -u
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH=src:.
L=results/extension_review/rev17/logs; S=scripts/extension_review/run_rev17_frozen_evals.py
mkdir -p "$L"
python $S endpoint bridge_k2 --device cuda > $L/gpu_endpoint_bridge.log 2>&1 &
for i in 0 1; do python $S scale --device cuda --shard $i/2 > $L/gpu_scale_$i.log 2>&1 & done
for i in 0 1 2 3 4; do python $S sealed5m --device cuda --shard $i/5 > $L/gpu_sealed_$i.log 2>&1 & done
for i in 0 1 2 3; do python $S ood5m --device cuda --shard $i/4 > $L/gpu_ood_$i.log 2>&1 & done
wait
echo "INCOMPLETE LOGS:"; grep -L "ALL BATCHES COMPLETE" $L/gpu_*.log
