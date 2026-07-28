# Stage 2.7 Preflight Audit

Date: 2026-07-28 (Asia/Tokyo)

## Repository

- Project: `/home/t462/Documents/Zacks_research/ReinforceLearning/Reachability_aware_UAV_Swarm_Defense/uav_swarm_defense_fast`
- Branch: `main`
- Starting commit: `24615b5` (`Harden Stage 2.6 learning baselines`)
- Starting tag: `stage2-v0.2.1`
- Remote state at preflight: `origin/main` at `24615b5`
- Git status: clean
- Package version: `0.2.1`

The existing tags were:

- `stage1-v0.1.1`
- `stage2-v0.2.0`
- `stage2-v0.2.1`

## Runtime

- Python: 3.14.4
- PyTorch: 2.12.0+cu130
- CUDA build: 13.0
- CUDA available: yes
- GPU: NVIDIA GeForce RTX 5090
- NumPy: 2.4.6

## Required quality gate

- Pytest: **93 passed** in 2.15 seconds
- Ruff lint: **passed**
- Ruff format check: **158 files already formatted**
- MyPy: **passed**, no issues in 115 source files

## Gate decision

The Stage 2.6 regression suite and all required static checks passed. Stage 2.7
implementation may proceed.
