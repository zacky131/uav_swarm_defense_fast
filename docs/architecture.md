# Architecture

```mermaid
flowchart TD
  A[YAML configuration] --> B[scenario generator]
  B --> C[PettingZoo parallel environment]
  C --> D[sensing + communication]
  D --> E[masked structured observations]
  E --> F[heuristic or flat/set/graph MARL policy]
  F --> G[guidance or future MPC]
  G --> H[constrained dynamics]
  H --> I[events + rewards + metrics]
  I --> C
```

State uses preallocated contiguous NumPy arrays. Physics, sensing, reachability,
and graph operations vectorize pairwise geometry. The environment owns all RNG
streams and optional rendering resources.

The Stage 3 actor/critic information split, relation encoders, pruning, and
capacity-portable checkpoint contract are documented in
[stage3_graph_architecture.md](stage3_graph_architecture.md).
