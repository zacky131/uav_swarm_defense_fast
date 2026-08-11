# Stage 4C Five-Seed Primary Statistics

Paired validation differences are M4 minus observable Hungarian.

| Metric | Mean difference | SD | Median | IQR | 95% bootstrap CI |
|---|---:|---:|---:|---:|---:|
| Interception | -0.001667 | 0.003727 | -0.001667 | 0.003333 | [-0.004667, 0.001333] |
| Return | -0.02497 | 0.30760 | -0.18530 | 0.23231 | [-0.22375, 0.24208] |
| Collision fraction | -0.000060 | 0.000824 | 0.000169 | 0.000548 | [-0.000708, 0.000529] |
| Boundary fraction | -0.000151 | 0.001309 | -0.000116 | 0.000936 | [-0.001112, 0.000938] |
| Energy | +0.001295 | 0.001606 | +0.000510 | 0.002137 | [0.000107, 0.002654] |

Bootstrap intervals use 20,000 deterministic paired training-seed resamples.
No mission or safety improvement is stable across the five training
replicates. The learned method completed five seeds (Gate D execution
requirement), but Gate C is not met.
