# Stage 4C Implementation and Results

## Outcome

Stage 4C establishes that observable one-to-one structure is useful, but it
does not validate mission fine-tuning strongly enough for a release tag.

- Gate A: **PASS**. Observable Hungarian plus conservative target conditioning
  exceeds H0 aggregate interception and reduces collision exposure.
- Gate B: **PASS**. Five Sinkhorn imitation seeds reach 0.9066 mean exact joint
  accuracy, valid projection 1.000, and zero projected duplicates.
- Gate C: **FAIL**. Five-seed mission fine-tuning has no meaningful stable
  mission, safety, resource, or failure-recovery advantage over Hungarian.
- Gate D: five learned training replicates completed.
- Gate E: **preserved**. Sealed and OOD files remain unopened.
- Release: **no `stage4-v0.4.0` tag**.

## Implemented

The branch adds deterministic observable track fusion, private defender
dummies, strengthened event/switching-aware Hungarian matching, hard
projection, partial repair, a target-conditioned relation actor, a
capacity-shared pairwise score network, masked linear/log-domain Sinkhorn,
deterministic dataset generation, imitation, mission fine-tuning, failure
injection evaluation, capacity tests, and CPU/CUDA latency measurement.

The allocator is correctly labeled a centralized observable tactical allocator
with decentralized low-level control. It does not receive hidden attackers,
future motion, global simulator truth, or critic-only features.

## Scientific interpretation

One-to-one projection removes the Stage 4B duplicate-assignment pathology and
the optimizer can improve the strong H0 controller modestly. The learned
scorer closely imitates that optimizer and preserves feasibility, but
score-function mission fine-tuning is noisy and does not produce a reproducible
five-seed gain. Failure-aware partial repair also does not recover failed
targets in the tested setting.

No formal safety, unrestricted capacity, decentralized allocation, or hardware
deployment claim is made. Tested score-network capacities are 3x8, 4x12,
5x16, 6x24, and 8x40.

## Preserved artifacts

Raw paired results are in `outputs/stage4c/`; the 500-episode dataset is in
`artifacts/stage4c_matching_dataset/`; retained checkpoints and resolved
training settings are under `runs/stage4c_*`. Large artifacts are intentionally
excluded from Git.
