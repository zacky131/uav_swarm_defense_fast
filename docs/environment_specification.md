# Environment Step Specification

One call to `step(actions)` executes in this exact order:

1. Require one action for every current defender and validate shapes, bounds,
   types, and finite values.
2. Apply hybrid deployment transitions and safe stable-slot target parsing.
3. Integrate active defender speed, heading, position, and energy.
4. Update active attackers using their scripted strategy and bounded turn rate.
5. Advance the integer step and simulation clock.
6. Materialize all stable-slot spawn events due at the new time.
7. Resolve captures first, then penetrations, then count unique defender
   collision pairs.
8. Compute independent signed reward components and update all accumulators.
9. Sense attackers, exchange delayed/lossy messages, and rebuild the
   reachability graph.
10. Evaluate natural termination and exact maximum-step truncation.
11. Build fixed-size local observations and return Parallel API dictionaries.

Captures precede line penetration so an attacker cannot count as both in one
step. Reserve defenders retain PettingZoo identities but ignore motion.

