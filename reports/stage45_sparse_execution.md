# Stage 4.5 Packed Sparse Relation Execution

The packed backend uses the frozen distance-relation actor's first message block and the same learned weights as the padded backend. Results below are CPU microbenchmarks after five warm-up iterations and over 20 timed iterations. Packed end-to-end latency includes construction of the packed batch; kernel latency excludes construction.

Maximum absolute padded-versus-packed error: `7.153e-07`. This passes the predeclared `1e-6` numerical-equivalence tolerance.

| Batch | top-k | Retained edges | Packed storage / padded | Packed kernel / padded | Packed end-to-end / padded |
|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 3 | 0.174x | 2.49x | 3.3x |
| 1 | 4 | 9 | 0.446x | 2.58x | 3.7x |
| 1 | full | 25 | 1.170x | 2.62x | 4.5x |
| 4 | 1 | 12 | 0.173x | 2.57x | 4.8x |
| 4 | 4 | 36 | 0.445x | 2.55x | 7.2x |
| 4 | full | 100 | 1.168x | 2.53x | 9.3x |
| 8 | 1 | 24 | 0.173x | 2.46x | 6.4x |
| 8 | 4 | 72 | 0.444x | 2.57x | 9.0x |
| 8 | full | 200 | 1.168x | 2.55x | 15.2x |
| 32 | 1 | 96 | 0.173x | 2.50x | 16.1x |
| 32 | 4 | 288 | 0.444x | 2.50x | 25.8x |
| 32 | full | 800 | 1.168x | 2.56x | 51.1x |
| 1024 | 1 | 3072 | 0.173x | 2.70x | 452.0x |
| 1024 | 4 | 9216 | 0.444x | 2.88x | 824.2x |
| 1024 | full | 25600 | 1.168x | 3.12x | 1906.6x |

## Result

Physical sparsity is demonstrated for storage, not latency. At top-k 1, packed tensors use about 17.3% of padded storage (an 82.7% reduction); at top-k 4 they use about 44.4%. Padded top-k retains the full physical tensor allocation, so its storage is unchanged. Packed full uses about 16.8% more storage because indices and graph metadata outweigh any sparsity when all relations are retained.

The current packed CPU implementation is slower: its relation kernel is roughly 2.5-3.1x the padded kernel, and Python-loop packing makes end-to-end latency substantially worse as batch size grows. Therefore Stage 4 makes a measured memory-sparsity claim only; it makes no sparse latency-speedup claim.

## Scope and limitations

- The benchmark covers one real frozen checkpoint layer and synthetic encoded inputs at the checkpoint's fixed capacity (4 defenders, 20 attackers).
- CPU peak allocator memory is not reported because the PyTorch CUDA peak-memory counter is unavailable on CPU; exact tensor storage is reported instead.
- Packing currently uses per-graph Python loops. A vectorized native or compiled packing kernel is required before reconsidering latency claims.
- The packed backend is numerically validated as a standalone relation block; it is not yet wired as the production actor's default backend.
