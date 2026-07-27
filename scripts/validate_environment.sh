#!/usr/bin/env bash
set -euo pipefail
conda run -n zacks python -m uav_swarm_defense.cli.validate_env --config configs/easy_debug.yaml
conda run -n zacks pytest -q
conda run -n zacks ruff check .
conda run -n zacks ruff format --check .

