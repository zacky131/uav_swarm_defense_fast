# Stage 4.6 Variable-Resource and Robustness Evaluation

The entire architecture and resource matrix were frozen before the OOD partition was opened. These are 100-scenario results from one frozen training seed (seed 0), so they are exploratory OOD evidence rather than a multi-training-seed confirmation. Every case uses fixed maximum capacities of 8 defenders and 40 attackers with masks controlling active/scheduled populations.

The learned hierarchy was rejected in Stage 4.4. Consequently, this section evaluates zero-shot capacity transfer of H0, the retained continuous distance-relation controller. It does not support a hierarchical generalization claim.

| Case | Method | Interception | Interceptions / mean active defender | Energy / interception | Active-defender time | Reserve usage | Uncovered-threat time | Reassignment latency |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 3d_8a | h0 | 0.905 | 2.413 | 0.0432 | 187.3 | 0.0 | 25.2 | N/A |
| 4d_12a | h0 | 0.952 | 2.855 | 0.0368 | 251.9 | 0.0 | 26.0 | N/A |
| 5d_16a | h0 | 0.978 | 3.128 | 0.0331 | 310.0 | 0.0 | 22.5 | N/A |
| 6d_24a | h0 | 0.975 | 3.898 | 0.0276 | 383.9 | 0.0 | 29.4 | N/A |
| 8d_40a | h0 | 0.978 | 4.893 | 0.0225 | 521.2 | 0.0 | 50.1 | N/A |
| one_failure_h0 | h0 | 0.901 | 3.423 | 0.0315 | 202.1 | 0.0 | 35.3 | N/A |
| one_failure_switching | switching | 0.757 | 2.878 | 0.0364 | 207.1 | 0.0 | 7.1 | 0.000 s |
| two_failures_h0 | h0 | 0.771 | 3.768 | 0.0302 | 163.2 | 0.0 | 55.3 | N/A |
| two_failures_switching | switching | 0.612 | 2.999 | 0.0367 | 165.6 | 0.0 | 23.2 | 2.077 s |
| late_reserve_activation | h0 | 0.951 | 3.104 | 0.0333 | 229.4 | 42.3 | 30.0 | N/A |

## Findings

Across the five no-failure population cases, H0 interception ranged from 0.905 (3/8) to 0.978 (5/16 and 8/40). This demonstrates execution and promising zero-shot behavior at the tested 8/40 capacity; it does not establish unrestricted scalability.

Relative to the paired 4/12 H0 result (0.952), one failure reduced interception to 0.901 and two sequential failures reduced it to 0.771. Late reserve activation recovered 0.951 interception and used 42.3 defender-seconds of reserve capacity, but this activation was an exogenous scenario event rather than a learned deployment decision.

Switching-aware Hungarian assignment reduced uncovered-threat time from 35.3 to 7.1 defender-independent threat-seconds in the one-failure case and from 55.3 to 23.2 in the two-failure case. It also reduced interception to 0.757 and 0.612, respectively, so it is not retained. Reassignment opportunities were sparse at the fixed failure instants: 0.08 per episode for one failure and 0.40 for two failures. Among recorded two-failure reassignments, mean latency was 2.077 seconds; the one-failure mean of zero seconds reflects only immediate successful cases.

## Limitations

- Only training seed 0 was run over the full OOD scenario partition. Seeds 1-4 remain as an executable guarded matrix.
- The Stage 4 hierarchical training distribution (3-6 active defenders, 8-24 attackers, 0-1 failures) was specified but not trained after the allocator failed its development retention gate.
- Population cases use uniform OOD spawning and fixed 8/40 tensor capacities; they are not directly comparable to the original multi-wave training metric.
- H0 has no discrete assignments, so reassignment latency is undefined. The switching baseline supplies that diagnostic but is weaker in mission performance.
