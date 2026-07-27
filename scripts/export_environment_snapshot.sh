#!/usr/bin/env bash
set -euo pipefail
mkdir -p reports
conda run -n zacks python --version > reports/python_version.txt
conda run -n zacks pip list --format=freeze > reports/installed_packages.txt
conda run -n zacks python -c "import platform, torch; print(platform.platform()); print(torch.__version__); print(torch.version.cuda); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'No GPU')" > reports/runtime_snapshot.txt
echo "Saved environment snapshot under reports/."

