#!/usr/bin/env bash
set -euo pipefail

if ! conda env list | awk '{print $1}' | grep -qx zacks; then
  echo "Conda environment 'zacks' was not found." >&2
  exit 1
fi

conda run -n zacks python --version
conda run -n zacks python -c "import importlib.util; s=importlib.util.find_spec('torch'); exec(\"import torch; print('Torch:', torch.__version__, 'CUDA:', torch.version.cuda)\") if s else print('PyTorch: not installed (optional)')"
conda run -n zacks pip install -e ".[dev,learning]"
conda run -n zacks python -c "import uav_swarm_defense; print('Import OK:', uav_swarm_defense.__version__)"
echo "Next: conda run -n zacks python -m uav_swarm_defense.cli.validate_env --config configs/easy_debug.yaml"
echo "Then: conda run -n zacks pytest -q"
