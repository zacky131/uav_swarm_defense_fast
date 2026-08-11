# Stage 3 Inference Benchmark Protocol

Actor inference is measured separately on CPU and CUDA at total decision batch
sizes 1, 4, 8, 32, and 1,024. Each measurement uses deterministic actions,
25 warm-up calls, at least 200 timed calls, `time.perf_counter`, and a CUDA
synchronization after every timed operation. CPU measurements use one PyTorch
intra-op thread and one inter-op thread by default, and the output records both
thread counts. This avoids allowing host thread-pool size to vary with the
launch environment.

For every device and batch size, report:

- p50, p95, and p99 total batch latency;
- p50 amortized time per agent;
- decisions per second.

The command also records model parameter bytes, peak process resident memory,
and CUDA peak allocated memory. Linux `ru_maxrss` is converted from KiB to
bytes. Peak process memory is cumulative within one benchmark process and is
therefore a conservative footprint, not an isolated tensor-allocation count.

Batch-1 total latency is the closest synthetic measure of one deployment
decision. Batch-4 is the primary fixed-team measure. Batch-1,024 amortized time
is a throughput measurement and must never be called deployment latency.
Benchmarks use identical local observation tensors and deterministic policy
heads. Critic latency is reported separately because centralized critics are
not executed by a decentralized deployed actor.

The reproducible command is:

```bash
conda run -n zacks python -m \
  uav_swarm_defense.cli.benchmark_policy_inference \
  RUN/checkpoints/best_mission.pt \
  --iterations 200 --cpu-threads 1 \
  --output outputs/stage3/inference/RUN.json
```

For the frozen sparsity study, add `--actor-top-k 1`, `2`, `4`, `8`, or `0`
(`0` means the full candidate graph). The checkpoint weights and every other
benchmark setting remain fixed.
