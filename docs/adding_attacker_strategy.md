# Adding an Attacker Strategy

1. Implement `desired_headings(world, indexes)` from
   `attackers.base.AttackerStrategy`. Do not mutate the read-only-by-contract
   world view.
2. Return one finite absolute heading per stable attacker index.
3. Register a stable YAML name in `attackers/registry.py`, an integer state ID
   in `core/enums.py`, and dispatch mapping in `envs/attacker_dynamics.py`.
4. Add deterministic unit tests, a scenario example, and document whether the
   method is heuristic or exact.

