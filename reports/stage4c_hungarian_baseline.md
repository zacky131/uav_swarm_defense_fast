# Stage 4C Observable Hungarian Baseline

## Decision

**Gate A: PASS.** Sinkhorn work is authorized. Stage 4C sealed and OOD
partitions remain unopened.

The deployed assignment boundary is a centralized observable tactical allocator
with decentralized low-level control. Track fusion receives only structured
observations, communication availability, and assignment history. Hard
projection uses one private dummy per defender and produced zero duplicate real
targets in every retained run.

## Retained method

- M0: H0 reward-low controller, no explicit assignment.
- M1: observable event-triggered Hungarian assignment with unchanged H0 motion.
- M2: the same Hungarian assignment plus the relation target conditioner at a
  conservative output blend of 0.02.

Training seeds 0, 1, and 2 used distinct Stage 4B base actors and newly trained
Stage 4C relation conditioners. Development has 30 paired scenarios per
training seed; validation has 50.

## Aggregate results across training seeds

| Split | Method | Interception | Return | Collision fraction | Boundary fraction | Energy |
|---|---:|---:|---:|---:|---:|---:|
| Development | M0 H0 | 0.87130 | 7.2342 | 0.003766 | 0.009703 | 0.22174 |
| Development | M1 Hungarian/base | 0.87130 | 7.2342 | 0.003766 | 0.009703 | 0.22174 |
| Development | M2 Hungarian/target | **0.87870** | **7.6180** | **0.003302** | **0.008119** | **0.21944** |
| Validation | M0 H0 | 0.86556 | 7.0300 | 0.003858 | **0.009930** | 0.22333 |
| Validation | M1 Hungarian/base | 0.86556 | 7.0300 | 0.003858 | **0.009930** | 0.22333 |
| Validation | M2 Hungarian/target | **0.86889** | **7.2111** | **0.003307** | 0.010022 | **0.22118** |

Validation interception by training seed:

| Seed | M0 | M2 | Paired difference |
|---:|---:|---:|---:|
| 0 | 0.91333 | 0.89833 | -0.01500 |
| 1 | 0.82667 | 0.84500 | +0.01833 |
| 2 | 0.85667 | 0.86333 | +0.00667 |

M2 exceeds H0 on mean validation interception, return, collision exposure, and
energy. Its mean boundary exposure is slightly worse on validation, so no
unqualified safety claim is made. Mean Hungarian solve latency was 0.550 ms per
allocation call on the validation runs.

## Scope and limitations

M1 intentionally leaves motion unchanged and therefore isolates assignment
feasibility rather than claiming a mission effect. The positive M2 result is
small and scenario-specific. It authorizes imitation of the optimizer; it does
not establish unrestricted scalability, formal safety, or superiority on the
still-sealed test sets.

Raw paired episode data are under `outputs/stage4c/gate_a_*`.
