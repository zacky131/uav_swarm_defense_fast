# Experiment and Reporting Checklist

## Scope freeze

- [x] Primary question is explicit local relation processing versus flat and set encoders.
- [x] Primary method is the frozen Stage 3 distance-pruned relation actor.
- [x] Stage 4B/4C appear only as negative supplementary context.
- [x] Existing tag `stage3-v0.3.0` was not moved.
- [x] No training or fine-tuning was launched.
- [x] No evaluator was launched on sealed or OOD partitions.
- [x] No background process was launched.

## Method description

- [x] Parameter sharing and decentralized actor inputs are stated.
- [x] Centralized team-value critic and training-only access are stated.
- [x] Squashed Gaussian policy and stored pre-tanh actions are stated.
- [x] PPO, GAE, clipping, entropy, value loss, active masks, and gradient clipping are stated.
- [x] Termination and truncation bootstrap treatment is stated.
- [x] Rollout length, vector environments, update epochs, minibatches, and learning-rate schedule are stated.
- [x] Curriculum transfer and checkpoint-selection rules are stated.
- [x] Training, validation, sealed, and OOD seed roles are separated.
- [x] Historical hardware and software versions are stated.

## Statistical reporting

- [x] Training seed is the primary replicate.
- [x] Mean, sample standard deviation, median, IQR, bootstrap interval, and individual seed values are packaged.
- [x] Bootstrap resample count and bootstrap seed are recorded.
- [x] Training-seed paired and scenario-paired comparisons are distinguished.
- [x] Three-seed graph-critic results are labeled exploratory.
- [x] Structural unavailability is not replaced by another checkpoint.

## Mission, safety, and compute

- [x] Mission outcomes include interception, penetration, perfect defense, return, and interception time.
- [x] Collision starts, pair-steps, contact duration, episode exposure, minimum separation, boundary entries, and boundary duration are separate metrics.
- [x] Model size, CPU/CUDA latency, throughput, and available GPU memory are reported.
- [x] Missing defensible wall-time results are marked unavailable.
- [x] Logical pruning is not described as physical sparsity.

## Artifact traceability

- [x] Required tables have LaTeX and CSV forms.
- [x] Required figures have PDF and PNG forms.
- [x] Each table cell and plotted series has a source-manifest record.
- [x] Frozen inputs are hashed in the source inventory.
- [x] Manuscript claim keys are validated against paper numbers and provenance.
- [ ] Replace `TODO_REFERENCE_*` entries with verified bibliography metadata before submission.
