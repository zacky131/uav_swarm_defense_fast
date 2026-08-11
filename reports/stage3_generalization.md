# Stage 3 Generalization Study

## Status and claim boundary

This report evaluates frozen Stage 3 policies without fine-tuning. The OOD
partition is disjoint from development, validation, and sealed in-distribution
partitions. OOD results are diagnostic evidence for the tested configurations,
not a claim of unrestricted zero-shot scalability.

## Frozen comparison

The comparison was fixed before opening the OOD partition:

- five training seeds of the retained reachability top-k actor;
- five training seeds of the retained generic distance-pruned relation actor;
- five frozen flat IPPO controls where the exact flat observation layout is
  structurally compatible;
- the deterministic Hungarian assignment heuristic.

Flat checkpoints are omitted from population configurations whose entity
capacities change their exact flattened observation layout. This is a
structural limitation of fixed-capacity flattening, not a failed numerical
evaluation. Graph checkpoint compatibility instead requires equality of
feature and relation schemas while allowing different padded entity
capacities.

## OOD suite

The population suite covers 3 defenders/8 attackers, 5/16, 6/24, and 8/40.
Additional configurations alter speed ratios, capture radius, wave timing,
attacker strategies, sector concentration, and a combined staggered-decoy
observation-robustness condition. Every configuration uses the 100 scenarios
in `stage3_ood_test_seeds.json`.

## Results

Values are means across five training-seed policy means. `F0` is omitted where
its exact flat observation layout is incompatible.

| OOD configuration | G2 distance | G5 reachability top-k | F0 flat IPPO | Hungarian |
|---|---:|---:|---:|---:|
| Population 3/8 | **0.853** | 0.540 | unavailable | 0.320 |
| Population 5/16 | **0.878** | 0.564 | unavailable | 0.472 |
| Population 6/24 | **0.882** | 0.604 | unavailable | 0.495 |
| Population 8/40 | **0.919** | 0.602 | unavailable | 0.566 |
| Dynamics and wave timing | **0.786** | 0.502 | 0.196 | 0.308 |
| Split and Apollonius attackers | **0.828** | 0.517 | 0.257 | 0.367 |
| Sector concentration | **0.820** | 0.581 | 0.340 | 0.387 |
| Staggered decoys + observation robustness | **0.806** | 0.521 | 0.249 | 0.392 |

G2 is the strongest method in every tested OOD configuration. This is evidence
for capacity-compatible execution and performance over the enumerated
populations, not unrestricted zero-shot scalability. G5 retains its
two-collapsed/three-strong training-seed pattern and does not overtake the
generic distance graph.

### OOD safety exposure

| OOD configuration | G2 collision fraction | G2 boundary fraction | G5 collision fraction | G5 boundary fraction |
|---|---:|---:|---:|---:|
| Population 3/8 | 0.0078 | 0.0640 | 0.0043 | 0.0419 |
| Population 5/16 | 0.0056 | 0.0462 | 0.0044 | 0.0292 |
| Population 6/24 | 0.0049 | 0.0403 | 0.0054 | 0.0233 |
| Population 8/40 | 0.0057 | 0.0521 | 0.0075 | 0.0272 |
| Dynamics | 0.0059 | 0.0495 | 0.0047 | 0.0331 |
| Attacker strategies | 0.0044 | 0.0356 | 0.0039 | 0.0282 |
| Sector | 0.0102 | 0.0608 | 0.0040 | 0.0441 |
| Staggered robustness | 0.0069 | 0.0657 | 0.0031 | 0.0418 |

G2 exceeds the validation boundary-contact threshold of 0.05 in the 3/8,
8/40, sector, and robustness configurations. G5 remains below that threshold
throughout this suite but has lower interception. Threshold comparison here is
diagnostic only: OOD data did not participate in checkpoint selection.

## Limitations

- Capacity compatibility proves that one schema-valid checkpoint can execute
  at the tested capacities; it does not establish performance outside them.
- Each OOD configuration changes a documented bundle of factors. Results do
  not identify a causal effect for an individual factor inside a bundle.
- Graph edges are internal policy-computation relations, not learned
  communication messages.
