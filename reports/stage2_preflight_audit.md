# Stage 2 Preflight Audit

Audit date: 2026-07-28

## Repository

- Project: `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast`
- Branch: `main`
- Initial Stage 2 commit: `82d6e5c`
- Remote: `https://github.com/zacky131/uav_swarm_defense_fast.git`
- Worktree at audit: clean and synchronized with `origin/main`

## Runtime

- Conda environment: `zacks`
- Python: 3.14.4
- PyTorch: 2.12.0+cu130
- CUDA build: 13.0
- CUDA available: yes
- GPU: NVIDIA GeForce RTX 5090

PyTorch is externally managed and was not modified.

## Baseline verification

- `pytest -q`: 44 passed
- `ruff check .`: passed
- `mypy src/uav_swarm_defense`: passed, 76 source files

The Stage 1 environment is a valid starting point. Stage 1.5 hardening is
required for capture-radius reachability, activation timing, event attribution,
target-conflict accounting, immutable scenario exports, and strict validation.

