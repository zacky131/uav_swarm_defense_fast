# Stage 4 Preflight Audit

## Provenance

- Stage 3 source tag: `stage3-v0.3.0`
- Stage 3 source commit: `dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`
- Stage 4 branch: `stage4-safety-hierarchy`
- Branch point was created by detaching the exact annotated Stage 3 tag before
  creating the new branch.
- Existing tags and Stage 3 artifacts were not modified.

## Environment

- Package at branch point: `0.3.0`
- Stage 4 development package: `0.4.0`
- Python: `3.14.4`
- PyTorch: `2.12.0+cu130`
- CUDA runtime reported by PyTorch: `13.0`
- CUDA available: yes
- GPU: NVIDIA GeForce RTX 5090
- NumPy: `2.4.6`

The ambient base Python was 3.13.13 and did not contain the project developer
dependencies. All verification and experiments therefore use the mandated
existing `zacks` Conda environment.

## Regression gates at branch point

- Pytest: `137 passed in 3.02s`
- Ruff lint: `All checks passed!`
- Ruff format: `223 files already formatted`
- MyPy: `Success: no issues found in 141 source files`
- Git worktree before branch creation: clean

Stage 3 regression tests passed, so Stage 4 development was permitted to
proceed.
