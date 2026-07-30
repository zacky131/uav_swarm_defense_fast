# Stage 4 Performance Benchmark

## Learned-policy and training cost

| Method | Actor parameters | Critic parameters | Actor latency | Training wall time |
|---|---:|---:|---:|---:|
| D-A | 70,164 | 48,513 | 1.106 ms | 0.44 h |
| D-C | 64,516 | 45,289 | 0.159 ms | 0.99 h |
| D-AC | 70,164 | 45,289 | 1.099 ms | 0.59 h |
| R-AC | 70,420 | 45,289 | 1.165 ms | 0.96 h |

Values are five-training-seed means from the Stage 4.1 CPU inference benchmark and training logs.

## Safety-filter cost

CBF mean p95 added latency is 12.67 ms; mean fallback/infeasibility rate is 8.4%. The seed-0 MPC screen reached 623.73 ms p95 on D-A and was rejected.

## Sparse relation execution

Packed and padded outputs agree within 7.153e-07. At batch 32/top-k 1, packed storage is 0.173 of padded, but its kernel is 2.50 times slower. At full relations, packed storage is 1.168 of padded and its kernel is 2.56 times slower. Padded remains the deployment default.

CPU peak allocator memory is unavailable, so exact tensor storage is reported. Packed end-to-end timings include Python packing and are slower than the isolated indexed kernel.
