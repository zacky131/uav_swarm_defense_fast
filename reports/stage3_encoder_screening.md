# Stage 3 Encoder Screening

## Protocol

The one-seed implementation screen used training seed 0, the Stage 2.7
fixed-layout mixed curriculum, 200,000 environment steps, and 50 validation
episodes per checkpoint. Checkpoint selection used the Stage 3 constrained rule:
maximize interception subject to collision contact fraction at most 0.02 and
boundary contact fraction at most 0.05. A separate 30-seed development
partition was used only as a diagnostic after training. No sealed-test seed was
used.

Two early batches were deliberately invalidated and excluded from every result:

1. `runs/stage3_invalidated_privacy_*` exposed hidden global state through
   derived flat-observation summaries.
2. `runs/stage3_invalidated_edge_embedding_*` bypassed the configured learned
   edge embedding.

Both defects were fixed, covered by regression tests, and the screening matrix
was restarted from scratch. The invalid directories are retained as negative
provenance rather than silently removed.

## Audited Phase 1 results

| Encoder | Selected validation interception | Selected validation mission score | Development interception | Collision contact fraction | Boundary contact fraction | Decision |
|---|---:|---:|---:|---:|---:|---|
| DeepSets | 0.3525 | 0.0359 | 0.3917 | 0.0048 | 0.0078 | retain as structured set control |
| Full relation | 0.7150 | 0.4934 | 0.7250 | 0.0045 | 0.0267 | reject from retained ladder |
| Distance top-k relation | 0.7475 | 0.4873 | **0.7542** | 0.0086 | 0.0144 | **retain as best generic graph** |
| Learned attention | 0.1550 | -0.2162 | 0.1417 | 0.0013 | 0.0017 | reject: weak mission performance |
| Reachability relation | 0.5050 | 0.2286 | 0.5250 | 0.0029 | 0.0264 | retain for semantic comparison |

Validation columns are from the checkpoint chosen by the constrained rank; the
development columns evaluate that same `best_mission.pt`. DeepSets reached a
higher raw validation interception of 0.5900 at 200,000 steps, but its 0.0275
collision contact fraction exceeded the 0.02 constraint, so that checkpoint
was correctly not selected. All selected candidates satisfy the declared
safety constraints. Distance top-k is selected over the nearly tied full
relation encoder because it has higher validation and development
interception, lower boundary exposure on development, and a sparse interaction
structure. This choice was made before sealed evaluation.

The paired development controls were random 0.1000, Hungarian assignment
0.5167, earliest-penetration 0.5042, and reachability-greedy 0.5042 mean
interception. Attention remained just above random but was not competitive.
Hungarian assignment exceeded the boundary contact constraint (0.1027);
earliest-penetration and reachability-greedy exceeded the collision constraint
(0.0734 and 0.4887). These scripted policies are retained as descriptive
controls, not treated as safety-feasible learned checkpoints.

## Parameter fairness

The flat Stage 2.7 actor has 64,516 trainable parameters. Relation actors have
70,164 parameters and reachability actors have 70,420, respectively 8.8% and
9.2% larger, within the declared approximately ±15% target.

| Method | Actor encoder | Actor head | Critic | Total | Node embedding | Edge embedding | Layers | Heads |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| DeepSets | 8,560 | 20,868 | 48,513 | 77,941 | 40 | 32 (unused) | 2 (unused) | 4 (unused) |
| Full relation | 64,656 | 5,508 | 48,513 | 118,677 | 40 | 32 | 2 | 4 (unused) |
| Distance relation | 64,656 | 5,508 | 48,513 | 118,677 | 40 | 32 | 2 | 4 (unused) |
| Attention | 15,200 | 5,508 | 48,513 | 69,221 | 40 | 32 (unused) | 2 (unused) | 4 |
| Reachability relation | 64,912 | 5,508 | 48,513 | 118,933 | 40 | 32 | 2 | 4 (unused) |
| Reachability top-k | 64,912 | 5,508 | 48,513 | 118,933 | 40 | 32 | 2 | 4 (unused) |

The shared M2 team-value critic accounts for 48,513 parameters in this screen.
Unused configuration fields are disclosed because they remain part of the
capacity-independent graph schema, but they do not create trainable modules for
the corresponding encoder.

## Negative result

Learned attention performed below the retained structured and relation
encoders. Stage 3 therefore makes no claim that generic attention is
advantageous in this task. Full relation encoding was competitive but did not
justify its dense edge set against distance pruning. These methods remain in
the implementation and tests but do not advance to the primary comparison.

## Three-seed retention gate

Using only the selected validation checkpoints for training seeds 0–2:

| Retained encoder | Seed 0 | Seed 1 | Seed 2 | Mean selected validation interception |
|---|---:|---:|---:|---:|
| DeepSets | 0.3525 | 0.4375 | 0.1650 | 0.3183 |
| Distance relation | 0.7475 | 0.8325 | 0.8425 | **0.8075** |
| Full reachability relation | 0.5050 | 0.5300 | 0.1575 | 0.3975 |
| Reachability top-k | 0.1825 | 0.6925 | 0.6000 | 0.4917 |

Distance relation remains the best generic and overall actor at this gate.
Top-k advances as the tactical-sparsity/reachability variant because it
improves the three-seed mean over full reachability, but its seed-0 safety
instability is carried forward explicitly. Reachability is not the main
positive result at this gate, so the prompt's conditional ten-seed
reachability confirmation is not triggered. All four retained encoders still
enter the required five-seed fixed-team primary comparison.

## Five-seed fixed-team validation freeze

After equal 200,000-step bridge and 500,000-step fixed-team opportunities, the
selected validation checkpoints were:

| Encoder | Seed 0 | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Mean | Range |
|---|---:|---:|---:|---:|---:|---:|---:|
| DeepSets | 0.618 | 0.542 | 0.133 | 0.595 | 0.492 | 0.476 | 0.133–0.618 |
| **Distance relation** | **0.858** | **0.858** | **0.950** | **0.778** | **0.883** | **0.866** | **0.778–0.950** |
| Full reachability | 0.785 | 0.828 | 0.125 | 0.127 | 0.550 | 0.483 | 0.125–0.828 |
| Reachability top-k | 0.120 | 0.795 | 0.858 | 0.888 | 0.145 | 0.561 | 0.120–0.888 |

Every selected checkpoint satisfies the validation contact constraints.
Distance relation is both strongest and most consistent. Reachability features
do not add value beyond distance in this controlled actor comparison, and both
reachability variants exhibit collapsed training seeds. This freeze preceded
the once-only sealed and OOD evaluations.
