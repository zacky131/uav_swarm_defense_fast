# Stage 4B OOD Generalization Decision

No Stage 4B OOD scenario was evaluated.

The H4 method was not eligible for freeze because the teacher-conditioned
controller, behavior-cloned hierarchy, target PPO, and joint validation gates
did not establish a mission, safety, or resource improvement over H0. Opening
the Stage 4B OOD partition after those failures would create an undeclared
selection path. The gate file therefore records:

```text
proceed_to_stage4b_ood: false
stage4b_ood_opened: false
```

The separate frozen Stage 4 H0 OOD completion is reported in
`stage46_completed_ood_statistics.md`. It cannot select or tune Stage 4B.
That study completed 5,000 episodes across five frozen training checkpoints;
fixed-capacity mean interception spans 0.911–0.959. Defender failures degrade
H0, and the tested switching heuristic further reduces interception by 0.203
for one failure and 0.235 for two failures.

Untested Stage 4B conditions include 3/8 through 8/40 capacities, one and two
defender failures, late arrivals, exogenous reserve activation, sensor noise,
missed detections, and packet loss. No performance is claimed for them.
