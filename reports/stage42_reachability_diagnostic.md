# Stage 4.2 Reachability Diagnostic

All policy retention decisions below use the 50-scenario validation partition. The oracle feature extractor uses simulator truth only in a separately labeled diagnostic path and is blocked from deployment and PPO training through the ordinary policy CLI.

| Variant | Mean interception | Collision contact (s) | Boundary contact (s) |
|---|---:|---:|---:|
| distance | 0.785 | 1.376 | 3.184 |
| observed | 0.943 | 0.524 | 2.156 |
| oracle | 0.667 | 2.396 | 2.024 |
| t_pen | 0.527 | 2.796 | 1.776 |
| t_int | 0.725 | 1.632 | 1.896 |
| rho | 0.828 | 1.988 | 2.248 |
| t_pen_t_int | 0.752 | 1.352 | 2.384 |
| confidence_age | 0.805 | 1.416 | 1.568 |
| reliability_gated | 0.145 | 1.264 | 0.096 |

Validation retained at most two observed variants: `observed` and `rho`.

## Oracle boundary and conclusion

The oracle computation and policy paths are verified. Their manifests record `oracle_features: true`, `deployment_allowed: false`, and `ground_truth_simulator_state`. The oracle actor receives truth-derived T_pen, T_int, and rho only for attacker slots already visible in its local observation; it remains a non-deployable diagnostic trained only through the dedicated oracle command.

## Fixed-team validation decision

| Variant | Training seeds | Mean interception | SD | Paired mean vs distance |
|---|---:|---:|---:|---:|
| distance | 3 | 0.876 | 0.053 | — |
| observed | 3 | 0.876 | 0.065 | -0.001 |
| rho | 3 | 0.880 | 0.035 | +0.004 |
| oracle | 1 | 0.825 | — | -0.007 (seed 0 only) |

Oracle reachability did not improve the seed-matched distance control. Observed reachability was effectively tied with distance and less stable; rho was also effectively tied over only three seeds. Under the preregistered decision rule, the current analytical reachability prior is therefore redundant or unsuitable for this architecture. It is removed from the Stage 4 primary method and retained as a negative/unstable ablation.

Fixed-team seed-level results and exact paired differences are archived in `outputs/stage4/stage42_statistics.json`.

Negative or unstable observed results are retained rather than hidden.
