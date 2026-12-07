# Task validation: torchrl_dreamerv3_compiled_reward

## 2026-12-07 source-documentation addendum

The review below records the 2026-12-06 execution and grading resources at
their original revision. The published workspace now removes one upstream
`two_hot_decode` docstring paragraph; see `docstring_sanitization.json` and
`.diff`. Of the 530 source-file hashes in the preserved official receipt,
529 still match published bytes; `model_based.py` differs only in that
docstring, with otherwise identical executable AST. Recorded execution and
calibration hashes remain unchanged. The later neutral instruction and
bounded admission revisions were checked locally, not relabeled as fresh
GPU/Harbor runs. No new GPU run of the documentation-sanitized source is
claimed by this addendum.

## Verdict

**READY**

Reviewed the Issue + Solution revision on 2026-12-06 against `skills/validate-task/SKILL.md`, the packaging instructions and the structured Issue contract at harness commit `fca4205ed575bc5d4513eca049c3465f8d04a488`. This is submission readiness within the numerical sampling, execution and isolation scopes below, not a frontier-agent difficulty result. The previous issue-only review remains in `previous_revision_6198298/validation_review.md`.

## Summary

The package contains a complete native DreamerV3 experiment, a real finite numerical fault in consumed imagined reward/value outputs, and an implemented repair tier. The Solution metric measures independently verified real optimizer updates, with full RL completion and general forward/gradient checks. It does not claim an unsupported episodic-return gain.

Recorded-source official startup evidence is `outputs/rerun/torchrl_dreamerv3_compiled_reward/20261206-091312/`; its submitted private copy is `evaluations/solution/verifier/calibration/official/outputs/rerun/torchrl_dreamerv3_compiled_reward/20261206-091312/`. Prepare succeeds, the experiment exits 0 without timeout, and `report.json` records `passed: true`. It reaches **4096 environment actions and 2049 optimizer updates**, including independent evaluations at actions 2048, 3072 and 4096. The report's rerun duration is 597.0128835 seconds. The separate historical original control has native duration 604.0761955 seconds.

## Findings

### BLOCKER

None.

### MAJOR

None.

### MINOR

None requiring a task change. Public historical observations intentionally retain raw capture filenames/hashes while the captures are private; export provenance explains the omission. The nine retained private tensor samples are small numerical audit tensors, not model weights or checkpoints. Original diagnostic stderr formatting remains preserved.

### QUESTIONS

None outstanding for submission readiness.

## Verification evidence

### Package, metadata and experiment

- `python3 -m autorlbench validate tasks/infrastructure/torchrl_dreamerv3_compiled_reward` returns `ok: true` and no issues. All packaged Python files parse. The Issue GT loads through `autorlbench.issue_eval.schema.load_ground_truth`; its one entity and two mechanisms describe the same historical defect, and its nonblocking evidence fields match the current frozen run.
- Issue instruction, verifier entrypoint and verifier README byte-match the shared scaffold. The Solution instruction's introduction and `Your job` section match the canonical Solution scaffold. It requires `report.md`, prohibits launching training/network access, and agrees with `run_spec.json` on launcher, fixed budget and outputs.
- README, task card and launch agree on the official digest/stack, one H800, from-scratch Pendulum-v1 DreamerV3, 16 environment workers, CPU replay, B16×T64, 255 bins, BF16, scan, Inductor/CUDA graphs and the complete horizon. The vendored framework performs actual collection, replay, world-model fitting, stochastic imagination, actor/critic optimization, target updates and independent evaluation with seed 100. Upstream MIT licensing remains included.
- Dependency preparation is unchanged: pinned pure Python assets are staged during the only networked phase, preserving the shared image's compiled stack. Current official prepare logs confirm imports and a real environment reset/step. Expected optional-extension/deprecation/cleanup warnings do not conceal a setup or training failure. No Git/bytecode/cache, reference repair or private grader material is placed in the evaluated workspace.

### Source and frozen evidence identity

- The public historical run is the original arm of fixed-image job 2111321, explicitly recorded as `author_direct_launch`. It is not mislabeled as an official receipt. The current official harness run is independently recorded in job 2111617.
- Every public evidence file matches the export manifest's final SHA256. Public diagnostics contain all 2049 consecutive real updates with the fixed action schedule and truthful first-two-state/all-15-imagined-step scope. Current reward/value/lambda update-3 standard deviations are approximately 0.38363821 / 0.36561471 / 0.51633412; same-natural-logits reward error reaches approximately 0.72965260. Independent returns are -1157.07556, -1839.66992 and -1284.63721. README, Oracle and GT distinguish these values from previous-revision controls.
- All **530 runtime source files** in `calibration/official/source_sha256.json` match the recorded workspace used by that run. After documentation sanitization, 529 match published bytes and `model_based.py` has the documented docstring-only difference. Runtime identity receipts report exact executed source matches for all three recorded controls. AST comparison confirms the repaired production modules differ from original only in `two_hot_decode`.
- The compact export's **87 file size/SHA256 pins** all verify. Its inventory contains 2049 raw capture hashes per arm, **6147** total; the author export verified these hashes. First/middle/final private samples remain available without shipping the full raw dump set. Original raw controls remain separately preserved.
- Every SHA256 in `calibration/grading_resource_identity.json` matches the final grading resources. No uncalibrated grading-source change is hidden after the recorded controls.

### Solution outcome and threshold

- `verified_optimizer_updates` counts actual optimizer updates only when that update's sampled consumed reward and next-value outputs independently satisfy the numerical check. It naturally begins at 0 before any real update. The final threshold of **2048.5** requires all **2049** integer-counted updates. This is verified training work, not a one-time unit test multiplied by an unchecked update count.
- One original, one reference and one alternative FP64 full run use the same image, data/environment, seed, initialization, budget and observation source; only the numerical repair differs. Independently executed asynchronous trajectories are not assumed identical. One run per implementation calibrates margins; no variance estimate is claimed.
- Original: **2/2049**, margin **2046.5 below** the threshold, with maximum scaled natural errors approximately **38729 reward / 38677 value**. Reference: **2049/2049**, margin **0.5 above**, maxima **0.00589349 / 0.02055968**. Alternative FP64: **2049/2049**, margin **0.5 above**, maxima **0.00107556 / 0.00117836**. Both materially different repairs pass, so acceptance is not patch matching.
- The natural tolerance is `2e-5 + 5e-5*abs(reference)`. An independent FP64 expectation uses stable exponential differences and the actual input-dtype support. Selected natural rows and every semantic case pass an independent 80-digit Decimal audit.
- Both repairs pass all **11** supplemental semantic/VJP cases: odd/even and non-antisymmetric supports, nonzero/batched/vector/shifted/saturated logits, FP16/BF16/FP32/FP64 contracts, and 255-bin mirrored/near-mirrored inputs. Output shape/dtype/device, input integrity, finite values and analytic logits gradients are checked. Actual compiled learner outputs supply the primary full-run numerical evidence.

### Grading integrity and negative checks

- Private source admission pins the fixed experiment and historical evidence. The public editable scope is existing scalar decoding utilities/wrappers under `rl/torchrl/modules/models/`, with unchanged signatures and optional local compilation boundaries. Initialization, support creation, encoding, projections, recurrent dynamics, activations, normalization, RNG, optimizer, objectives, launcher and observation producer remain protected.
- Candidate module top-level code is never imported by the grader. Restricted pure numerical definitions reach a separate `python -I` worker; IO, arbitrary imports/Torch APIs, global mutation, source-encoding bypasses and in-place writes are rejected. This narrow contract is not advertised as an unrestricted Python sandbox.
- The worker requires one complete RL summary, fixed actions/updates and evaluation steps, exactly 2049 observations, the real action schedule, declared shapes/dtypes, immutable support and matching capture receipts. It rejects nonfinite recorded tensors/losses/metrics, missing artifacts and failed updates. Early passing records cannot replace the final horizon.
- The **seven-case negative regression passes** in the official image: repaired control accepted; missing final observation, missing summary, forged JSON claims over original bad tensors, protected training-source changes, constant-zero and detached decoder rejected for their intended reasons. Original evidence hashes remain unchanged. Admission regression additionally rejects effectful changes, alternate source encodings, class/support changes and zero-projection bypasses.

### Official startup and isolation scope

- Current `command.sh`, wrapper command/exit receipts and report bind the exact task to the genuine `python3 -B -m autorlbench rerun` invocation. Native CLI recording uses `autorlbench/__main__.py`; the wrapper preserves the Python module invocation. The supported local backend runs inside the declared digest-pinned platform container, not an arbitrary development host.
- Prepare exits 0 in 12.38 seconds. Rerun logs include three real evaluation milestones and trained losses; final artifacts contain the complete 2049-update history. No dependency/image/model/dataset failure occurs before real training. `report.json` reports exit 0 and `timed_out: false`.
- Prior official namespace probes remain preserved under their original revision scope: 25 filesystem/proc/IPC checks passed and 24 external-network attempts were denied. They are not relabeled as a current-source full Harbor evaluation. The current local startup proves reproducibility; task evaluation relies on the shared harness's private surfaces and isolated fresh Solution rerun. The shared image PATH integration issue remains a platform boundary, with no hidden shared-runtime edit in this task.

## Scope boundaries

Numerical health is sampled at the first two posterior states across all 15 imagined steps for reward and next value on every update; it is not an exhaustive proof about every training tensor. Full RL completion and semantic/VJP checks prevent an isolated synthetic reproducer or zero/detach substitution from constituting success. The explicit repair scope accepts different correct arithmetic and local compile boundaries while preserving the experiment.

The evidence establishes a finite numerical fault and an auditable implemented-repair acceptance path. It does not establish a stable episodic-return penalty, multiple-seed variance, identical asynchronous trajectories, full current-source Harbor integration or a frontier-agent failure rate. These limitations are explicit and do not prevent submission of the declared Issue + Solution task.

## What to do next

1. Commit and update the existing single PR with this Issue + Solution revision.
2. Preserve complete raw controls, official rerun and export receipts privately, outside the evaluated workspace.
3. Let maintainers assess difficulty and evaluate within their shared runtime.
