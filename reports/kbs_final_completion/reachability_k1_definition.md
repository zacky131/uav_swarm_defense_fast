# Reachability-k1 definition

This is the existing observed Reachability top-k actor with `graph_top_k` changed from `2` to `1`. Under the historical implementation this changes the analytically ranked attacker channel only. No selector, feature, network, critic, PPO, curriculum, reward, or checkpoint rule is changed.

- Teammates: all valid teammate relations are retained, exactly as in the historical Reachability top-2 implementation; `graph_top_k` does not prune DD edges for this actor.
- Attackers: highest `observed reachability margin + penetration urgency - normalized distance` score.
- Consequently, the only changed bandwidth is the analytically ranked attacker channel (`2 -> 1`). The control is not falsely described as a fully matched DD+AD budget.
- Exact ties use the stable padded slot index in float64; zero-valid neighborhoods retain no relation and aggregate to zero.
- Selector function: `uav_swarm_defense.graph_learning.local_edges.build_local_actor_graph`.
- Actor parameters: 70,420; M2 critic unchanged.
