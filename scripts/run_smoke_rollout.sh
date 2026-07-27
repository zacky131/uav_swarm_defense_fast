#!/usr/bin/env bash
set -euo pipefail
conda run -n zacks python -m uav_swarm_defense.cli.rollout \
  --config configs/easy_debug.yaml \
  --policy nearest_attacker \
  --episodes 1 \
  --seed 42 \
  --output outputs/smoke

