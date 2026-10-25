#!/usr/bin/env bash
# Evaluate information-matched local scripted controllers (CPU; deterministic, no training).
cd "$(dirname "$0")/../.."
source ~/miniconda3/etc/profile.d/conda.sh && conda activate zacks
export OMP_NUM_THREADS=2 PYTHONPATH=src
O=results/extension_review/rev18/heuristics; mkdir -p $O
H="local_nearest_lead_tuned local_doctrine_lead_tuned"
run(){ test -e "$O/$1/comparison_summary.json" && return; python -m uav_swarm_defense.cli.compare_algorithms --env-config "$2" --seed-file "$3" --heuristics $H --output "$O/$1" --device cpu > "$O/$1.log" 2>&1; echo "DONE $1"; }
run common configs/stage2/fixed_team_multi_wave.yaml configs/evaluation/stage3_sealed_test_seeds.json &
run bank configs/stage2/fixed_team_multi_wave.yaml configs/evaluation/kbs_confirmatory_test_seeds.json &
run sealed configs/stage2/fixed_team_multi_wave.yaml paper/reproducibility/sealed_eval_manifest/scenarios.json &
run scale configs/extension_review/scale/environment_8d40a.yaml configs/evaluation/stage3_sealed_test_seeds.json &
for c in ood_population_3d8a ood_population_5d16a ood_population_6d24a ood_population_8d40a ood_dynamics ood_attacker_strategies ood_sector_concentration ood_staggered_decoys_robustness; do run ood_$c configs/stage3/$c.yaml configs/evaluation/stage3_ood_test_seeds.json & done
wait; echo SCRIPTED_DONE
