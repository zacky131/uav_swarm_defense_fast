# Stage 4B.4 Hungarian-Teacher Low-Level Controller

The initial full-guidance controller failed validation, reaching only
0.637-0.650 interception versus 0.913-0.968 for H0 and increasing persistent
collision contact to 13.7-15.3 seconds. This negative result is retained.

A target-guidance blend was screened on the development partition only.
Blend `0.02` was frozen before its final blended validation because it reached
0.981 development interception versus 0.978 for H0 while reducing collision
contact from 1.36 to 0.70 seconds.

| Training seed | H0 interception | Teacher interception | H0 collision contact | Teacher collision contact | Duplicate assignments | Urgent unassigned | Target changes | Target action alignment |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.968 | 0.952 | 0.680 | 0.928 | 319.4 | 0.0 | 35.9 | 0.691 |
| 1 | 0.913 | 0.907 | 0.924 | 0.624 | 338.0 | 0.0 | 32.7 | 0.722 |
| 2 | 0.965 | 0.952 | 0.756 | 0.720 | 313.8 | 0.0 | 35.4 | 0.728 |

The blended teacher is stable and nontrivially target-conditioned. It
eliminates urgent-unassigned steps and slightly improves mean collision
contact, but its mean interception (0.937) remains below H0 (0.949).
Duplicates are high when defenders outnumber active threats because early
curriculum deliberately forbids no-target while any observable threat exists.

Gate decision: the strict mission gate is not passed. Downstream imitation is
retained as an exploratory recovery attempt, but Stage 4B cannot earn a
positive hierarchy claim or release tag unless later learned allocation
recovers this deficit on untouched sealed data.
