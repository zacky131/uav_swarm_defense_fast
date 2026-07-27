#!/usr/bin/env bash
set -euo pipefail
conda run -n zacks python -m uav_swarm_defense.cli.benchmark \
  --config configs/saturation.yaml --steps "${1:-10000}" --seed 42

