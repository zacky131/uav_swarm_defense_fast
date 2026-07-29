# Stage 3 Preflight Audit

- Audit date: 2026-07-29 (Asia/Tokyo)
- Stage 2.7 tag commit: `7098e9b106bc5c64d068d9e9e21e55246656eed1`
- Stage 3 branch: `stage3-graph-marl`
- Starting package version: `0.2.2`
- Python: `3.14.4`
- PyTorch: `2.12.0+cu130`
- CUDA build: `13.0`
- CUDA available: yes
- GPU: NVIDIA GeForce RTX 5090
- NumPy: `2.4.6`
- Pytest: 107 passed
- Ruff lint: passed
- Ruff format check: 176 files formatted
- MyPy: passed for 119 source files
- Starting worktree: clean

The branch was created directly from immutable tag `stage2-v0.2.2`. Stage 2.7
regression tests were clean before Stage 3 implementation began.

## Post-implementation verification

- Package version: `0.3.0`
- Pytest: 137 passed
- Ruff lint: passed
- MyPy: passed for 141 source files
- Required primary training: 20/20 exact-budget runs complete
- Sealed test: complete after architecture freeze
- OOD suite: 8/8 configurations complete without fine-tuning
- Invalidated privacy and edge-embedding runs: retained but excluded

The final verification commands are rerun after report generation and archive
hashing; the freeze is created only if they remain clean.
