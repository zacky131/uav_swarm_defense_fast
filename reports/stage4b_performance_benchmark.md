# Stage 4B Target-Allocator Performance Benchmark

The seed-0 BC pointer actor was benchmarked with four defender observations
and capacity for 20 attackers. Each measurement uses 200 warmup calls and
5,000 timed forward passes.

| Metric | CPU | CUDA |
|---|---:|---:|
| Batch latency, four defenders | 0.1645 ms | 0.2404 ms |
| Per-defender latency | 41.12 µs | 60.10 µs |

The actor has 23,042 parameters and its checkpoint is 98,545 bytes. CUDA is
slower at this tiny batch because launch overhead dominates. Both latencies
are far below the two-second high-level option interval (`K=10`, `dt=0.2`);
environment simulation and low-level inference remain the larger execution
costs.

These are isolated inference measurements on the recorded preflight host, not
end-to-end throughput or embedded-hardware guarantees.
