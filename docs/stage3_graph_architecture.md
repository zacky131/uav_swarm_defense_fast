# Stage 3 Structured and Graph Architecture

Stage 3 changes representation while keeping the Stage 2.7 PPO implementation
shared. The decentralized actor consumes one defender's structured local
observation; it never receives `env.state()` or a global graph. The centralized
critic may consume the full deterministic state during training.

## Local actor path

The fixed flat observation is decoded into masked ego, defender, attacker, and
asset tensors. Hidden detections and packet-dropped teammates have a false mask
and zero features. All actor-side reachability quantities are recomputed from
the observed positions and velocities in those tensors.

Available encoders are:

- DeepSets with masked entity pooling;
- relation message passing with dense or distance-pruned edges;
- learned masked attention;
- relation message passing with observed-reachability edge features;
- observed-reachability message passing with deterministic top-k pruning.

Defender-defender and defender-attacker relations have separate edge encoders.
Relation actors apply two residual, layer-normalized message-passing updates.
Top-k ties resolve by score and then stable entity slot. Empty neighborhoods
produce a finite zero aggregate.

The resulting embedding feeds the unchanged squashed-Gaussian actor head.
Training and deterministic evaluation therefore reuse the Stage 2.7 pre-tanh
action, log-probability, masking, optimizer, and checkpoint paths.

## Global critic path

The optional graph team critic parses `env.state()` into global defender,
attacker, asset, and defender-attacker relation tensors. It pools those
relations into one shared team value. This graph is a CTDE training input only
and cannot be passed through the actor interface.

The primary actor screen uses the frozen M2 flat team-value critic so actor
representation is the controlled variable. A separate ablation compares:

- graph actor with M2 team-value critic;
- flat actor with graph team critic;
- graph actor with graph team critic.

## Checkpoint portability

Schema 3.0 records feature dimensions, relation names, embedding dimensions,
message-passing depth, aggregation, attention heads, pruning, normalization,
and action dimension. Compatibility requires that schema to match but does not
require equal entity capacities. Normalization formulas must match; recorded
physical reference values may change for the declared dynamics OOD tests and
are recomputed from that target environment.

Graph actor weights do not depend on the number of entity slots. Deployed
actor-only evaluation can therefore rebuild the local tensor layout for a new
capacity. A graph critic is likewise capacity-independent. A flat M2 training
critic is not portable across state dimensions, so actor-only evaluation
intentionally does not restore that unused critic. Flat Stage 2 actors retain
their exact-layout compatibility requirement.

## Interpretation boundary

Graph pruning is local policy-side computation. It is not learned
communication, does not modify the environment communication channel, and
does not imply formal safety or zero-shot scalability by itself.
