# Architecture

```mermaid
flowchart TD
  A[YAML configuration] --> B[scenario generator]
  B --> C[PettingZoo parallel environment]
  C --> D[sensing + communication]
  D --> E[structured observations + graph]
  E --> F[heuristic or future MARL policy]
  F --> G[guidance or future MPC]
  G --> H[constrained dynamics]
  H --> I[events + rewards + metrics]
  I --> C
```

State uses preallocated contiguous NumPy arrays. Physics, sensing, reachability,
and graph operations vectorize pairwise geometry. The environment owns all RNG
streams and optional rendering resources.

