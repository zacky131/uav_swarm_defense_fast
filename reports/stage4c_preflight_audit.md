# Stage 4C Preflight Audit

| Field | Value |
|---|---|
| Source branch | `stage4b-target-curriculum` |
| Source commit | `051bfdfe7e6425ab00e9fb65a7798ab6d71654b2` |
| Stage 4C branch | `stage4c-structured-matching` |
| Package version | `0.4.0` |
| Python | `3.14.4` |
| PyTorch | `2.12.0+cu130` |
| CUDA runtime | `13.0` |
| CUDA available | `true` |
| GPU | NVIDIA GeForce RTX 5090, 32,607 MiB |
| NVIDIA driver | `580.173.02` |
| Tests | 216 passed |
| Ruff lint | passed |
| Ruff format | passed, 337 files |
| MyPy | passed, 195 source files |
| Initial Git status | clean |

The Stage 4B negative scientific freeze is intact. Existing tags were not
modified. Stage 4C sealed and OOD partitions are protected from trainer and
checkpoint-selection access.
