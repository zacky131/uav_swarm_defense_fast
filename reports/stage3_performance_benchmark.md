# Stage 3 Performance Benchmark

## Parameter allocation

| Method | Actor encoder | Actor head | Critic | Total | Node emb. | Edge emb. | Layers | Heads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| F0 flat IPPO | 0 | 64,516 | 64,385 | 128,901 | — | — | — | — |
| C0 M1 agent-conditioned MAPPO | 0 | 161,796 | 133,377 | 295,173 | — | — | — | — |
| C1 M2 team-value MAPPO | 0 | 64,516 | 48,513 | 113,029 | — | — | — | — |
| S1 DeepSets + M2 | 8,560 | 20,868 | 48,513 | 77,941 | 40 | — | — | — |
| G1/G2 generic relation + M2 | 64,656 | 5,508 | 48,513 | 118,677 | 40 | 32 | 2 | — |
| G3 attention + M2 | 15,200 | 5,508 | 48,513 | 69,221 | 40 | — | — | 4 |
| G4/G5 reachability relation + M2 | 64,912 | 5,508 | 48,513 | 118,933 | 40 | 32 | 2 | — |
| Flat actor + graph critic | 0 | 64,516 | 45,289 | 109,805 | 40 critic | — | — | — |
| Reachability actor + graph critic | 64,912 | 5,508 | 45,289 | 115,709 | 40 | 32 | 2 | — |

M2 actor-only transfer has the same allocation as C1. Hungarian and scripted
heuristics have no learned parameters. Relation actors are 8.8%–9.2% larger
than the 64,516-parameter flat actor, inside the declared approximately ±15%
fairness band; a separate enlarged flat control is therefore not required.

## Timing protocol

`stage3_inference_benchmark_protocol.md` defines synchronized CPU/CUDA p50,
p95, and p99 total latency at batches 1, 4, 8, 32, and 1,024. Batch 1 and batch
4 are deployment-oriented synthetic measurements. Batch 1,024 is reported only
as amortized throughput. Actor and critic calls are separate because the
centralized critic is not deployed with the decentralized actor.

Benchmarks run sequentially after training processes stop. The output also
records model bytes, peak process RSS, and peak CUDA allocation. Training CSVs
provide rollout environment-steps/s, PPO updates/s, update duration, and CUDA
memory for every seed.

## Isolated inference results

All values are synchronized p50 total batch latency. Batch-1 p95 is included
to expose tail behavior. Each row uses one representative frozen checkpoint
and 200 timed calls per batch/device.

| Method | CPU actor b1 p50/p95 | CPU actor b4 p50 | CUDA actor b1 p50/p95 | CUDA actor b4 p50 | CUDA critic b1 p50 | CUDA peak |
|---|---:|---:|---:|---:|---:|---:|
| F0 IPPO | 21.5/22.2 µs | 28.8 µs | 72.2/83.5 µs | 63.3 µs | 37.6 µs | 39.2 MB |
| C0 M1 | 26.9/28.1 µs | 43.4 µs | 70.0/80.9 µs | 63.2 µs | 39.2 µs | 44.0 MB |
| C1 M2 | 21.5/22.0 µs | 28.4 µs | 72.7/84.2 µs | 63.5 µs | 37.0 µs | 39.0 MB |
| S1 DeepSets | 84.7/88.7 µs | 103.2 µs | 233.5/246.4 µs | 252.9 µs | 38.8 µs | 46.9 MB |
| G2 distance | 350.9/357.6 µs | 418.1 µs | 888.5/1227.1 µs | 929.8 µs | 38.3 µs | 62.8 MB |
| G4 reachability | 312.9/334.6 µs | 377.0 µs | 757.6/775.1 µs | 785.7 µs | 37.2 µs | 63.1 MB |
| G5 top-k | 341.8/352.6 µs | 409.0 µs | 844.2/862.8 µs | 882.7 µs | 38.4 µs | 63.1 MB |
| GC flat actor | 20.9/22.1 µs | 28.0 µs | 73.9/85.2 µs | 63.7 µs | 263.1 µs | 82.9 MB |
| GAC reachability | 312.8/326.4 µs | 375.6 µs | 763.2/812.3 µs | 776.4 µs | 256.9 µs | 83.1 MB |

On this small fixed-team workload, CPU is faster than CUDA for a single actor
call because CUDA launch/synchronization overhead dominates. G2 costs about
16.3× F0 CPU batch-1 latency and 12.3× F0 CUDA batch-1 latency, although its
absolute batch-4 call remains below 1 ms. The graph critic is approximately
7× the CUDA batch-1 latency of M2's critic. These synthetic synchronized calls
exclude environment and observation-building time.

The complete JSON contains p50/p95/p99 and throughput for all required batches,
including 1,024. Batch-1,024 values are reported only as amortized throughput,
never as deployment latency.

## Training throughput

| Method | Median rollout steps/s | Median PPO updates/s | Maximum training CUDA memory |
|---|---:|---:|---:|
| DeepSets | 522.6 | 2.094 | 93.7 MB |
| Distance relation | 508.6 | 1.502 | 181.0 MB |
| Reachability relation | 503.4 | 1.516 | 181.6 MB |
| Reachability top-k | 509.2 | 1.494 | 181.6 MB |

Final-run rows are aggregated over all five seeds. Graph PPO updates are about
28% slower than DeepSets and use roughly twice its peak training allocation.
Wall-clock time from early oversubscribed/invalidated screening is excluded.
