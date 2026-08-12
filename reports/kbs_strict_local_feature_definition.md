# Strict-local actor feature definition

The strict-local switch preserves all tensor dimensions. It changes only the actor observation; the M2 critic remains centralized during training. `target_action_mask` is not flattened by `ObservationAdapter` and the motion-only policy has no target action, so it is not an actor input in this experiment.

| feature | normal source | strict-local | reason | code location |
|---|---|---|---|---|
| ego position, velocity, heading, speed, energy, active state | onboard state | retained | direct ego state | builder.py:49-63 |
| distance to protected line | ego position + fixed line | retained | locally computable from known mission geometry | builder.py:63 |
| remaining horizon | onboard mission clock | retained | locally available elapsed time and fixed horizon | builder.py:64,187 |
| assigned-target-active | simulator assignment + global target activity | zeroed | assignment/global activity | builder.py:66-68 |
| role | simulator defender role | zeroed | assignment/service information | builder.py:68 |
| teammate relative state within sensor range | local geometric sensing model | retained | local relation geometry | builder.py:74-85 |
| communication-only teammate visibility | communication adjacency | removed from mask | not onboard-sensed | builder.py:76-79 |
| communication-link indicator | communication adjacency | zeroed | mission communication metadata | builder.py:103-108 |
| same-target indicator | two simulator assignments | zeroed | assignment information | builder.py:90-111 |
| visible attacker relative position/velocity | local sensor/track | retained | local geometric observation | builder.py:117-164 |
| penetration time, urgency, reachability margin | local track + known dynamics/line | retained | locally computable threat quantities | builder.py:123-159 |
| attacker group ID | simulator attacker state | zeroed | simulator-global label | builder.py:160-164 |
| locally visible attacker count | attacker visibility mask | retained | local sensed summary | builder.py:166,181 |
| nearest visible attacker line distance | local track + fixed line | retained | local sensed summary | builder.py:167-180 |
| spawn progress | global spawn index | zeroed | simulator-global mission progress | builder.py:182,190-193 |
| interception progress | global interception count | zeroed | simulator-global mission progress | builder.py:183,190-193 |
| penetration progress | global penetration count | zeroed | simulator-global mission progress | builder.py:184,190-193 |
| validity masks | local visibility/range tests | retained | required to distinguish absent entities | builder.py:72-80,115-116 |
| centralized critic state | training environment state | unchanged | CTDE training-only; never actor input | learning/trainer.py and mappo.py |
