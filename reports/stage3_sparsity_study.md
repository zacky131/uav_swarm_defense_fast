# Stage 3 Reachability Sparsity Study

## Intervention

This study holds the retained reachability top-k checkpoint weights and all
environment settings fixed, then overrides attacker-edge retention at
`k = 1, 2, 4, 8, full`. Ties are resolved deterministically by score and then
entity slot. Evaluation uses the 30-scenario development partition and is not
used to reopen architecture or checkpoint selection.

For each intervention the study records mission and safety metrics, candidate
and retained edges, edge density, degrees, empty-neighborhood frequency, edge
turnover, reachability-feasible edge fraction, synchronized latency, and
process/device memory.

## Results

| Intervention | Retained edges/sample | Interception | Collision fraction | CUDA batch-1 p50 | CUDA peak memory |
|---|---:|---:|---:|---:|---:|
| k=1 | 3.83 | 0.163 | 0.000 | 836 µs | 63.15 MB |
| k=2 | 4.68 | 0.163 | 0.000 | 846 µs | 63.15 MB |
| k=4 | 5.91 | 0.144 | 0.000 | 842 µs | 63.15 MB |
| k=8 | 5.93 | 0.144 | 0.000 | 836 µs | 63.15 MB |
| full | 5.93 | 0.144 | 0.000 | 756 µs | 63.13 MB |

This frozen checkpoint is the weak seed-0 G5 policy, so the small development
interception difference is not evidence for a robust mission gain. Logical
edge count falls by 35% from full to k=1, but memory is unchanged and latency
does not improve. Full is slightly faster in this isolated measurement. Thus
RQ4 has a negative computational answer for the current padded implementation:
tactical pruning changes logical graph structure but does not realize sparse
kernel execution.

![Stage 3 sparsity study](stage3_sparsity_study.png)

## Interpretation boundary

The implementation uses padded dense masked PyTorch tensors. A reduction in
retained logical edges therefore need not reduce allocated tensor memory or
latency. Any such negative result is reported directly. Policy graph edges are
not environment communication messages.
