# Knowledge-validity diagnostics

Frozen actors were replayed on the existing common 100-scenario set. Logging reconstructed
the exact edge masks from actor inputs before each action and did not change policy behavior.
The statistics are descriptive; they are not a new causal training comparison.

| Method | Mean edge duration (s) | Switches / 100 defender steps | Immediate capture alignment | Within 0.5 s | Within 1.0 s | TTP rank-1 | Reachability rank-1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Canonical nearest k=1 | 2.584 | 3.481 | 0.993 | 0.994 | 0.994 | 0.719 | 0.740 |
| Random k=1 | 0.382 | 42.414 | 0.440 | 0.762 | 0.895 | 0.492 | 0.491 |
