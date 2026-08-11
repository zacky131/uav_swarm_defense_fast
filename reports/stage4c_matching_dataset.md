# Stage 4C Matching Dataset

The retained dataset contains 500 episodes and 10,559 joint high-level
decisions (17--45 per episode, mean 21.118). It was generated from development
seeds only. Derived episode seeds are deterministic, and splitting by
`episode_index % 5` creates an episode-disjoint 80/20 train/validation split.

Stored fields include defender and threat features, active/communication/source
masks, previous assignment, assignment age, teacher score matrix, teacher hard
matrix, episode ID, scenario seed, and step. No simulator-truth position,
future state, or critic-only feature is stored.

Canonical content SHA-256:
`45f1b7f9dc288eb7b67796590381e74a970c4e2ccb88698b152f7dd60a7ae624`.
The archive is under `artifacts/stage4c_matching_dataset/`.
