# Stage 4C Performance Benchmark

Batch-1 p50 component latency in milliseconds:

| Device | Population | Score | Sinkhorn | Projection | Total p50 | Total p95 | Total p99 |
|---|---:|---:|---:|---:|---:|---:|---:|
| CPU | 4x12 | 0.183 | 0.832 | 0.180 | 1.191 | 1.703 | 1.921 |
| CPU | 6x24 | 0.158 | 0.854 | 0.202 | 1.212 | 4.889 | 7.122 |
| CPU | 8x40 | 0.179 | 0.878 | 0.212 | 1.269 | 4.569 | 6.616 |
| CUDA | 4x12 | 0.291 | 2.778 | 0.451 | 3.519 | 118.763 | 193.524 |
| CUDA | 6x24 | 0.283 | 2.824 | 0.511 | 3.611 | 8.741 | 11.805 |
| CUDA | 8x40 | 0.281 | 2.811 | 0.522 | 3.612 | 8.139 | 10.920 |

The small sequential workload favors CPU and CUDA has a one-time outlier in the
4x12 sample. Batch sizes 1, 4, 8, and 32 and all three populations are retained
in `outputs/stage4c/performance_benchmark.json`. The current benchmark loops
over scenarios rather than using a fused batched kernel; therefore it does not
claim optimized GPU throughput. A direct Stage 4B categorical timing was not
repeated, so no cross-implementation speedup is claimed.
