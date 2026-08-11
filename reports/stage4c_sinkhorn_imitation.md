# Stage 4C Sinkhorn Imitation

Gate B passes across five training seeds.

| Metric | Mean | SD | Range |
|---|---:|---:|---:|
| Exact joint accuracy | 0.9066 | 0.0127 | 0.8883--0.9179 |
| Per-defender accuracy | 0.9707 | 0.0035 | 0.9657--0.9740 |
| Teacher-cost regret | 0.0266 | 0.0076 | 0.0196--0.0369 |
| Switch agreement | 0.9901 | 0.0020 | 0.9878--0.9920 |
| Private-dummy precision | 0.9649 | 0.0085 | 0.9550--0.9737 |
| Private-dummy recall | 0.9945 | 0.0009 | 0.9933--0.9957 |

Every projected assignment is valid and every projected real-target duplicate
count is zero. Mean duplicate soft preferences are approximately 0.01--0.02 per
decision and are removed by projection. The checkpoint schema contains feature
dimensions, shared score-network schema, and Sinkhorn settings, not maximum
entity capacities.
