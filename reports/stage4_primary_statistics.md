# Stage 4 Primary Statistics

Training seed is the primary replicate for confirmed comparisons. Scenario-level differences are paired descriptive evidence, not independent replicates.

## Confirmed architecture comparison (five training seeds)

| Method | Mean interception | SD | Median | IQR | 95% bootstrap interval |
|---|---:|---:|---:|---:|---:|
| D-A | 0.849 | 0.069 | 0.861 | 0.058 | [0.793, 0.900] |
| D-C | 0.184 | 0.118 | 0.140 | 0.015 | [0.123, 0.290] |
| D-AC | 0.732 | 0.349 | 0.823 | 0.172 | [0.420, 0.938] |
| R-AC | 0.874 | 0.072 | 0.869 | 0.044 | [0.814, 0.930] |

D-A is retained. D-AC's mean paired training-seed difference from D-A is -0.117 and includes one collapsed seed. D-C remains weak. R-AC is a comparator, not evidence that reachability caused improvement; the observed-versus-oracle diagnostic rejected that interpretation.

## Sealed five-seed safety comparison

| Candidate | Interception | Collision contact | Collision episodes | Boundary contact | Relative interception loss |
|---|---:|---:|---:|---:|---:|
| Reward-low | 0.914 | 1.088 s | 0.812 | 2.568 s | -8.5% |
| CBF | 0.782 | 1.780 s | 0.572 | 1.354 s | 7.6% |

Reward-low is the primary engineering trade-off. It improves interception and boundary contact but reduces collision contact by only 5.7%. CBF reduces collision-episode frequency and boundary contact while increasing collision contact by 54.3%. Neither meets both 50% collision targets.

## Exploratory results

The learned high-level actor has 41542 parameters and the high-level critic has 68545. Its deterministic target policy collapsed to no-target, so it is rejected.

The seed-0 OOD study uses 100 paired scenarios per case. H0 interception is 0.905 at 3/8 and 0.978 at 8/40. One and two failures yield 0.901 and 0.771. These are one-training-seed exploratory results.
