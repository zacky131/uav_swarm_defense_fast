# Stage 2.7 Performance Benchmark

Benchmarks ran on the CUDA device reported in the preflight audit with a batch
of 1,024 agents. Latencies include synchronized GPU execution. Rollout and PPO
rates come from representative training runs; process RSS is the peak observed
by the benchmark process.

| Model | Actor params | Critic params | Actor µs/agent | Critic µs/agent | Rollout steps/s | PPO updates/s | Peak GPU | Peak RSS |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| IPPO local critic | 64,516 | 64,385 | 0.0706 | 0.0307 | 694 | 5.69 | 74.7 MB | 1.095 GiB |
| MAPPO M1 agent-conditioned | 64,516 | 50,305 | 0.0701 | 0.0357 | 717 | 9.96 | 71.6 MB | 1.106 GiB |
| MAPPO M2 team-value | 64,516 | 48,513 | 0.0706 | 0.0314 | 731 | 10.07 | 71.1 MB | 1.107 GiB |

M2 is both smaller and faster than M1 in this controlled measurement. Its
selection is primarily scientific—alignment with the shared reward and better
three-seed mission performance—but it does not impose a runtime penalty.
Final five-seed jobs were sometimes run concurrently, so their wall-clock rates
are not used for this hardware comparison.

Machine-readable measurements are retained in
`outputs/stage27/performance_benchmark.json`.
