#!/usr/bin/env bash
# Privileged scripted controllers on the sealed set, plus the common test as a reproduction check (CPU; deterministic).
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 PYTHONPATH=src
O=results/extension_review/rev19/heuristics_privileged; mkdir -p $O
H="nearest_pursuit hungarian_pursuit hungarian_lead"
python -m uav_swarm_defense.cli.compare_algorithms --env-config configs/stage2/fixed_team_multi_wave.yaml --seed-file configs/evaluation/stage3_sealed_test_seeds.json --heuristics $H --output $O/common --device cpu > $O/common.log 2>&1 &
python -m uav_swarm_defense.cli.compare_algorithms --env-config configs/stage2/fixed_team_multi_wave.yaml --seed-file paper/reproducibility/sealed_eval_manifest/scenarios.json --heuristics $H --output $O/sealed --device cpu > $O/sealed.log 2>&1 &
wait; echo PRIVILEGED_DONE
