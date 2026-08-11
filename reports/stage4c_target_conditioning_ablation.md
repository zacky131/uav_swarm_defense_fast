# Stage 4C Target-Conditioning Ablation

The Stage 4C relation conditioner injects the assigned-target indicator and
target latent into shared attacker relations, the message gate, the aggregated
ego update, actor hidden state, and a desired-direction auxiliary head. The
alignment coefficient anneals from zero to 0.1 over 40 epochs.

All three retained latent-relation training replicates used 12,000 observable
allocator samples. Full-dataset behavior MSE was 0.00725--0.00757 and
turn-direction agreement was 0.929--0.956.

On the first ten development scenarios for seed 0:

| Variant | Interception | Collision fraction | Boundary fraction | Return |
|---|---:|---:|---:|---:|
| H0 | 0.8583 | 0.004821 | 0.011906 | 6.5351 |
| Latent + alignment, blend 1.00 | 0.6500 | 0.003584 | 0.019861 | 0.7245 |
| Latent + alignment, blend 0.10 | 0.8833 | 0.002153 | 0.019627 | 7.1661 |
| Latent + alignment, blend 0.02 | **0.9083** | **0.001966** | **0.007950** | **8.6395** |

Full relation-output replacement is a negative result: imitation accuracy does
not imply closed-loop mission compatibility. The retained 0.02 blend is a
conservative integration of relation processing with the strong base actor.
The relation-indicator-only implementation is retained as a structural
ablation, but validation selection favored the target-latent plus alignment
form used for the three-seed Gate A comparison.
