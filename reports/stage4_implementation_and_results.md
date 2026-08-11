# Stage 4 Implementation and Results

Evidence snapshot commit before this final report: `1b10ab9b7e0f49d70afc3613345fff65843d185c`. Package version: `0.4.0`. Source baseline: `stage3-v0.3.0` at `dd5873fe36a3f61fa0f42f1d4ffb8f26c3ccc5f5`.

## Confirmed positive results

- D-A remains a stable five-seed controller at 0.849 mean interception. The weak D-C control confirms that relational actor structure contributes more than replacing only the critic.
- Reward-low training reaches 0.914 mean sealed-test interception and reduces boundary exposure, with all five training seeds complete.
- Packed top-k execution is numerically equivalent and reduces exact tensor storage by 82.7% at top-k 1.

## Negative and diagnostic results

- D-AC is unstable (0.732 mean, 0.349 SD) and is not retained.
- Oracle reachability did not rescue the reachability variants; reachability is removed from the primary method.
- Neither retained safety intervention met both 50% collision targets. No formal safety guarantee is claimed.
- The learned tactical allocator collapsed to no-target. Classical assignment produced nontrivial metrics but reduced interception.
- Packed sparse execution reduces storage but is slower on CPU.

## OOD and resource results

After the architecture freeze, one training seed was evaluated on all 100 OOD scenarios for each requested resource case. H0 executed from 3/8 through 8/40 with 0.905-0.978 interception. Failure performance fell to 0.901 for one failure and 0.771 for two. Exogenous late reserve activation reached 0.951. Switching-aware assignment reduced uncovered-threat time but reduced interception and was not retained.

## Verification and artifacts

- Tests: 184 passed.
- Ruff lint: passed.
- Ruff format: 294 files formatted.
- MyPy: 172 source files passed.
- Stage 4 checkpoint ledger: 448 files; ledger SHA-256 `b8c4b5f3faeef26880feb950867ca3345e6220fd1e6ef8c795d037b0a87bf04e`.
- Raw episode CSV/JSON evidence remains under `outputs/stage4/`; training checkpoints remain under `runs/` and are immutable inputs to the reports.

## Acceptance and release decision

Stage 4 is implemented but does not pass the full scientific acceptance gate. The learned allocator's target decisions are trivial, the requested hierarchical variable-resource curriculum was not completed, and OOD confirmation currently covers only training seed 0. The guarded launcher `scripts/run_stage46_remaining.sh` covers seeds 1-4.

Therefore no `stage4-v0.4.0` tag is created. Existing tags remain unchanged. This is an explicit incomplete scientific freeze under the prompt's long-run fallback, not a validated Stage 4 release.

## Recommended next entry point

Before expanding scope, jointly pretrain target-conditioned low-level motion with Hungarian assignments, then introduce learned target-only decisions before roles or reserve actions. Pair that curriculum with vectorized packed construction and a revised safety objective that distinguishes collision starts from persistent contact. Run the remaining four OOD checkpoint seeds only after that implementation is frozen; do not reopen reachability work without a new oracle-positive diagnostic.
