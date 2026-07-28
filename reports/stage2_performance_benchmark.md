# Stage 2 Performance Benchmark

Measurements were collected on 2026-07-28 in the `zacks` environment using
Python 3.14.4, PyTorch 2.12.0+cu130, and an NVIDIA GeForce RTX 5090. Results are
single runs and should be treated as engineering diagnostics, not formal
statistical comparisons.

## Environment benchmark

The supplied saturation benchmark was rerun for 10,000 environment steps.

| Measurement | Stage 1 report | Hardened Stage 2 tree |
|---|---:|---:|
| Steps/s | approximately 631 | 608.49 |
| Mean latency | not recorded | 1.601 ms |
| p95 latency | not recorded | 2.603 ms |
| Resident memory | not recorded | 59.21 MiB |

No speedup is claimed. The measured hardened result is about 3.6% below the
previous reported value; runtime noise and added event bookkeeping are both
plausible contributors.

## Synchronous vector wrapper

The easy motion configuration was stepped for 300 vector calls per
measurement using deterministic zero actions.

| Environments | Vector calls/s | Aggregate environment steps/s |
|---:|---:|---:|
| 1 | 1369.30 | 1369.30 |
| 4 | 345.43 | 1381.71 |
| 8 | 171.43 | 1371.41 |
| 16 | 86.13 | 1378.09 |

The first implementation is intentionally single-process, so aggregate
throughput remains roughly constant as environments are added.

## Rollout and PPO throughput

- IPPO final rollout collection: 1124.03 environment steps/s.
- MAPPO final rollout collection: 1103.64 environment steps/s.
- Synthetic IPPO PPO updates: 22.11 updates/s.
- Synthetic active samples processed: 22,637.79 samples/s.
- Maximum allocated GPU memory: approximately 67.9 MB.
- Process resident memory during the CUDA PPO microbenchmark: 2000.7 MiB,
  including the CUDA/PyTorch runtime.

GPU utilization percentage was not sampled with a sufficiently reliable
time-series tool. The very small 64-by-64 smoke networks are latency-bound and
are not expected to saturate an RTX 5090.
