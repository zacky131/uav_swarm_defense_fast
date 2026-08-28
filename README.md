# UAV Swarm Defense: Reproducible MARL Framework

This repository contains the code, configurations, seed manifests, tests, and
analysis programs for the UAV swarm-defense experiments. Generated checkpoints,
episode data, reports, figures, notebooks, and manuscript files are deliberately
not stored in Git. A clean clone can recreate them under the ignored `runs/`,
`outputs/`, `reports/`, `paper/`, and `artifacts/` directories.

The principal study compares flat and set-based PPO/MAPPO actors with typed
distance-relation actors, analytical reachability ranking, MAGAT-inspired soft
attention, CASEC-inspired learned sparsification, explicit relation budgets, and
mechanism controls. Training seed is the experimental replicate.

## Repository contents

```text
configs/   environment, learning, evaluation-seed, and protocol definitions
src/       environment, policies, networks, training, and evaluation package
scripts/   guarded training/evaluation launchers and artifact generators
tests/     unit, regression, schema, and reproducibility tests
README.md  this single canonical reproduction guide
```

Generated directories are local-only:

```text
runs/       checkpoints, manifests, CSV logs, TensorBoard events, dashboards
outputs/    episode-level evaluations and aggregate metrics
reports/    generated statistics, protocol freezes, and provenance
paper/      generated tables and PDF/PNG figures (manuscript source is not shipped)
artifacts/  generated datasets and archives
```

## 1. Installation

The reference workflow uses Linux, Bash, Conda, Python 3.10 or newer, and an
NVIDIA CUDA GPU. PyTorch is intentionally not installed by `pyproject.toml`;
install the build matching the local CUDA driver first.

```bash
git clone https://github.com/zacky131/uav_swarm_defense_fast.git
cd uav_swarm_defense_fast

conda create -n zacks python=3.10 -y
conda activate zacks

# Install an appropriate PyTorch build before this command.
python -m pip install -e '.[all]'
```

An existing `zacks` environment can instead use:

```bash
bash scripts/setup_zacks.sh
```

Validate the installation before spending compute:

```bash
conda run --no-capture-output -n zacks python -c \
  "import torch; print(torch.__version__, torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"

conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.validate_env \
  --config configs/easy_debug.yaml

conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.inspect_spaces \
  --config configs/default.yaml

conda run --no-capture-output -n zacks pytest -q
conda run --no-capture-output -n zacks ruff check .
conda run --no-capture-output -n zacks mypy src scripts/kbs
```

Result-dependent tests are skipped in a clean clone and become active after the
corresponding generated checkpoints/reports exist.

## 2. Quick environment and training checks

Run one deterministic scripted rollout:

```bash
conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.rollout \
  --config configs/multi_wave.yaml \
  --policy reachability_greedy \
  --episodes 2 --seed 42 \
  --output outputs/quick_rollout
```

Run a short PPO smoke experiment with live progress and visualizations:

```bash
conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.train \
  --learning-config configs/learning/mappo_smoke.yaml \
  --env-config configs/stage2/easy_motion.yaml \
  --run-name mappo_smoke_seed42 \
  --seed 42 --progress --tensorboard --plot-training
```

TensorBoard runs in a second terminal:

```bash
conda run --no-capture-output -n zacks tensorboard \
  --logdir runs --port 6006
```

Open `http://localhost:6006`. Training dashboards are also written below each
run's `reports/` directory. Every full command below runs in the foreground,
refuses ambiguous incomplete directories, and skips verified complete units.

## 3. Reproduction rules

Follow the phases in order.

1. Train and select checkpoints using only the validation manifest.
2. Freeze the method/checkpoint definition before accessing common or bank data.
3. Evaluate all methods on the identical scenario manifests.
4. Do not tune, retrain, or reselect checkpoints after test access.
5. Keep seeds `0 1 2 3 4` as the five independent training replicates.
6. Treat the 400-scenario bank as precommitted but previously accessed by later
   follow-ups; the 500-scenario final bank is the prospective holdout.

Use `--max-parallel 1` for conservative reproduction. Increase it only after
checking GPU memory, CPU utilization, RAM, and storage throughput. To resume a
valid interrupted Stage 3 matrix, add `--resume-incomplete`.

## 4. Standard IPPO and MAPPO references

The flat IPPO curriculum contains bridge, mixed-bridge, and fixed-team phases:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/ippo_bridge.yaml \
    --env-config configs/stage2/fixed_layout_curriculum.yaml \
    --run-name "stage27_ippo_bridge_seed${seed}" --seed "${seed}" \
    --progress --tensorboard --plot-training

  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/ippo_mixed_bridge.yaml \
    --env-config configs/stage2/fixed_layout_mixed_curriculum.yaml \
    --run-name "stage27_ippo_mixed_bridge_seed${seed}" --seed "${seed}" \
    --initialize-from "runs/stage27_ippo_bridge_seed${seed}/checkpoints/best_mission.pt" \
    --transfer-mode actor_and_critic \
    --progress --tensorboard --plot-training

  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/ippo_fixed_team_long.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "stage27_ippo_fixed_phaseb_full_seed${seed}" --seed "${seed}" \
    --initialize-from "runs/stage27_ippo_mixed_bridge_seed${seed}/checkpoints/best_mission.pt" \
    --transfer-mode actor_and_critic \
    --progress --tensorboard --plot-training
done
```

Train the fixed-team MAPPO scratch reference over the same five seeds:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_fixed_team.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "mappo_fixed_seed${seed}" --seed "${seed}" \
    --progress --tensorboard --plot-training
done
```

The sealed Stage 3 comparison also includes a team-value MAPPO curriculum and
two transfer controls. Train the bridge once per seed, then initialize both the
actor-and-critic and actor-only final phases from the same selected bridge
checkpoint:

```bash
for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_bridge.yaml \
    --env-config configs/stage2/fixed_layout_curriculum.yaml \
    --run-name "stage27_mappo_m2_bridge_seed${seed}" --seed "${seed}" \
    --progress --tensorboard --plot-training

  parent="runs/stage27_mappo_m2_bridge_seed${seed}/checkpoints/best_mission.pt"

  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_fixed_team_long.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "stage27_mappo_fixed_full_transfer_seed${seed}" --seed "${seed}" \
    --initialize-from "${parent}" --transfer-mode actor_and_critic \
    --progress --tensorboard --plot-training

  conda run --no-capture-output -n zacks \
    python -m uav_swarm_defense.cli.train \
    --learning-config configs/learning/mappo_fixed_team_long.yaml \
    --env-config configs/stage2/fixed_team_multi_wave.yaml \
    --run-name "stage27_mappo_fixed_actor_only_seed${seed}" --seed "${seed}" \
    --initialize-from "${parent}" --transfer-mode actor_only \
    --progress --tensorboard --plot-training
done
```

## 5. Core structured actors and graph-critic controls

Inspect each matrix before adding `--execute`:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py retained_bridge
```

Train the four retained structured actors over five seeds, first on the
200,000-transition bridge and then the 500,000-transition fixed-team phase:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py retained_bridge \
  --max-parallel 1 --monitor --execute

conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py primary_final \
  --max-parallel 1 --monitor --execute
```

Train the controlled graph-critic cells:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py critic_bridge \
  --max-parallel 1 --monitor --execute

conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py critic_final \
  --max-parallel 1 --monitor --execute
```

Resume after a terminal or machine interruption with, for example:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_matrix.py primary_final \
  --max-parallel 1 --monitor --resume-incomplete --execute
```

## 6. Curriculum-matched controls

These commands train Flat+M2, distance without derived threat fields, and the
Distance+GraphCritic factorial cell. Each invocation performs both curriculum
phases for one seed.

```bash
for condition in flat_m2 distance_geometry_only distance_graph_critic; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks \
      python -m scripts.kbs.train_condition "${condition}" --seed "${seed}"
  done
done
```

## 7. MAGAT-inspired and CASEC-inspired PPO controls

These are continuous-control adaptations of the source relation-selection
principles, not exact reproductions of the original algorithms.

```bash
for method in magat casec; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks \
      python scripts/train_magat_casec_baselines.py "${method}" --seed "${seed}"
  done
done
```

Optional one-update smoke checks use seeds outside the evidence set:

```bash
conda run --no-capture-output -n zacks \
  python scripts/train_magat_casec_baselines.py magat \
  --seed 9000 --smoke --overwrite-smoke
conda run --no-capture-output -n zacks \
  python scripts/train_magat_casec_baselines.py casec \
  --seed 9001 --smoke --overwrite-smoke
```

## 8. Relation-budget study

The original prespecified configuration is distance `k=2`, trained in Section
5. The later follow-ups are `k=1`, `k=4`, and all valid relations.

```bash
for condition in k1 k4 all_valid; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks \
      python -m scripts.kbs.train_topk "${condition}" --seed "${seed}"
  done
done
```

## 9. Random-selection and shared-message controls

Generate the local protocol freeze before training:

```bash
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_final_mechanism_ablations protocol
```

Train the two mechanism controls:

```bash
for method in random_k1 untyped_k1; do
  for seed in 0 1 2 3 4; do
    conda run --no-capture-output -n zacks \
      python -m scripts.kbs.train_final_mechanism_ablation \
      "${method}" --seed "${seed}"
  done
done

conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_final_mechanism_ablations checkpoints
```

`untyped_k1` is the implementation/run identifier for the shared-message
`k=1` control.

## 10. Reachability-k1 and strict-local controls

Freeze and train the analytical Reachability-k1 condition:

```bash
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_reachability_k1 protocol

for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m scripts.kbs.train_reachability_k1 --seed "${seed}"
done

conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_reachability_k1 checkpoints
```

Freeze and train the strict-local actor-interface control:

```bash
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_final_two_issues strict-local

for seed in 0 1 2 3 4; do
  conda run --no-capture-output -n zacks \
    python -m scripts.kbs.train_strict_local --seed "${seed}"
done
```

## 11. Frozen common-test evaluation

Run these commands only after all corresponding checkpoints are complete and
validation-selected.

```bash
# Core Stage 2/3 comparison.
conda run --no-capture-output -n zacks python scripts/run_stage3_sealed.py
conda run --no-capture-output -n zacks python scripts/analyze_stage3_primary.py

# Curriculum-matched KBS cells.
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_common --device cuda

# MAGAT/CASEC cells.
conda run --no-capture-output -n zacks \
  python scripts/evaluate_magat_casec_baselines.py --device cuda

# Relation-budget cells.
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_topk common --device cuda

# Mechanism controls.
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_final_mechanism_ablation \
  random_k1 common --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_final_mechanism_ablation \
  untyped_k1 common --device cuda

# Analytical and strict-local controls.
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_reachability_k1 common --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_strict_local common --device cuda
```

## 12. Confirmatory bank, OOD, and prospective holdout

Evaluate the precommitted 400-scenario bank:

```bash
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_confirmatory --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_topk confirmatory --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_final_mechanism_ablation \
  random_k1 bank --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_final_mechanism_ablation \
  untyped_k1 bank --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_reachability_k1 bank --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_strict_local confirmatory --device cuda
```

Evaluate the eight OOD conditions:

```bash
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_ood.py --proposed reachability_topk --max-parallel 1
conda run --no-capture-output -n zacks python scripts/analyze_stage3_ood.py

conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_learned_ood magat --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_learned_ood casec --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_final_two_issues k1-ood
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_k1_ood --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.evaluate_strict_local ood --device cuda
```

The prospective 500-scenario manifest is already source-controlled. Generate
local checkpoint/freeze records, seal them, and then evaluate every method:

```bash
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_final_untouched_bank prepare
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.freeze_final_untouched_bank seal

for method in nearest_k1 original_k2 random_k1 shared_k1 reachability_k1; do
  conda run --no-capture-output -n zacks \
    python -m scripts.kbs.evaluate_final_untouched_bank \
    "${method}" --device cuda
done
```

## 13. Generate statistics, tables, and figures

The following commands train nothing. They read frozen logs/checkpoints and
write all products into ignored local directories.

```bash
# Core Stage 3 statistics, latency, and logical-sparsity studies.
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_performance.py --iterations 200
conda run --no-capture-output -n zacks \
  python scripts/run_stage3_sparsity.py --iterations 200
conda run --no-capture-output -n zacks python scripts/analyze_stage3_sparsity.py

# MAGAT/CASEC summaries.
conda run --no-capture-output -n zacks \
  python scripts/summarize_magat_casec_results.py
conda run --no-capture-output -n zacks \
  python scripts/plot_magat_casec_results.py

# Main KBS tables, statistics, robustness, and mechanism outputs.
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.benchmark_relations --iterations 100
conda run --no-capture-output -n zacks python -m scripts.kbs.generate_artifacts
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_final_strengthening_artifacts --section all
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_final_two_issues_artifacts all
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_final_mechanism_artifacts statistics

# Objective qualitative replay and final mechanism outputs.
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_same_scenario_figure all --device cuda
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_final_mechanism_artifacts finalize

# Reachability/final-bank tables and Rev6 learning/message diagnostics.
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_final_completion_artifacts all
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_rev5_training_behavior
conda run --no-capture-output -n zacks \
  python -m scripts.kbs.generate_rev6_completion --device cuda
```

Expected machine-readable outputs include:

```text
outputs/**/paired_episode_metrics.csv
reports/kbs_rev5_restructure/training_behavior_aggregated.csv
reports/kbs_rev6_completion/learning_dynamics_per_seed.csv
reports/kbs_rev6_completion/learning_dynamics_summary.csv
reports/kbs_rev6_completion/relational_message_diagnostics_per_seed.csv
reports/kbs_rev6_completion/relational_message_diagnostics_summary.csv
paper/tables/*.csv and *.tex
paper/figs/*.png and *.pdf
paper/figures/*.png and *.pdf
```

The repository does not distribute the paper manuscript. The generated tables,
figures, CSVs, and statistics are the reproducible scientific products; authors
can import them into any journal template.

## 14. Monitoring, interruption, and safe restart

- `conda run --no-capture-output` keeps progress visible.
- Never add `&` to long commands unless independently managing logs and process
  lifecycle.
- Training refuses an existing run unless it is explicitly resumed.
- Matrix jobs can use `--resume-incomplete`; individual trainer jobs can use
  `--resume runs/NAME/checkpoints/latest.pt`.
- Evaluators skip verified complete units and reject ambiguous partial output.
- Move a genuinely invalid partial directory aside before retrying; do not use
  broad deletion commands.
- Run TensorBoard with `--logdir runs`, not a result subdirectory that contains
  no event files.

## 15. Framework API

```python
import numpy as np

from uav_swarm_defense import UAVSwarmDefenseParallelEnv

env = UAVSwarmDefenseParallelEnv("configs/easy_debug.yaml")
observations, infos = env.reset(seed=42)
while env.agents:
    actions = {agent: np.zeros(2, dtype=np.float32) for agent in env.agents}
    observations, rewards, terminations, truncations, infos = env.step(actions)
print(env.get_metrics())
env.close()
```

The motion action is `[acceleration, turn_rate]` in `[-1, 1]^2`. Local actor
observations are masked and decentralized; `env.state()` is reserved for the
centralized critic. Scenario YAML files recursively override `configs/default.yaml`
and are strictly validated. Unknown or physically invalid fields fail early.

## 16. Attacker-mode visualization

Generate one GIF for each built-in attacker behavior:

```bash
conda run --no-capture-output -n zacks \
  python -m uav_swarm_defense.cli.visualize_attacker_modes \
  --config configs/stage2/fixed_team_multi_wave.yaml \
  --output-dir outputs/attacker_mode_samples \
  --policy assignment --seed 42 --fps 10 --frame-stride 3
```

This produces `direct`, `reactive`, `apollonius_approx`, and
`coordinated_split` simulations using the same seed and defender policy.

## License

MIT. See `LICENSE`.
