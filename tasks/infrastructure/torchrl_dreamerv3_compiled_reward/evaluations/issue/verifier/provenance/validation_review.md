# Task validation: torchrl_dreamerv3_compiled_reward

## Verdict

**READY**

Reviewed `tasks/infrastructure/torchrl_dreamerv3_compiled_reward` against the repository `skills/validate-task/SKILL.md`, packaging rules and current structured-GT contract at harness commit `fca4205ed575bc5d4513eca049c3465f8d04a488`. This is a task-submission readiness verdict for the completed issue-only package, within the execution and isolation scopes recorded below.

## Summary

The package contains a complete native DreamerV3 online RL experiment, a preserved historical floating-point defect, exact-source natural frozen evidence and a generic diagnosis instruction. Its single scored cause is supported by same-natural-logits analysis and separately identified earlier repair controls; the task does not turn a short one-seed return curve into a repair-performance claim.

Official startup evidence is `outputs/rerun/torchrl_dreamerv3_compiled_reward/20261206-033039/`. Prepare completed in 12.28 seconds; the experiment completed with exit 0 in 585.330624 seconds without timeout, and `report.json` says `passed: true`. The actual learner history contains 129 distinct training records through **4096 environment actions and 2049 optimizer updates**, beyond the required two non-initialization steps. The native experiment summary elapsed time is 569.0578145980835 seconds, as correctly quoted in the task card.

## Findings

### BLOCKER

None.

### MAJOR

None.

### MINOR

None requiring a task change. The intentionally thinned public telemetry JSONL retains its truthful `tensor_file` and `tensor_sha256` historical references, while the eight raw dumps are private. Their omission is documented and all originals remain available in the author archive; retaining these identity fields does not assert that the public directory is byte-complete.

### QUESTIONS

None outstanding for this submission review.

## Verification evidence

### Package, metadata and scoring

- `python3 -m autorlbench validate tasks/infrastructure/torchrl_dreamerv3_compiled_reward` passed with `ok: true` and no issues, including after final metadata refresh.
- `autorlbench.issue_eval.schema.load_ground_truth` passed. The Oracle and GT agree on one required concrete symbol, `two_hot_decode`, and two minimal mechanisms: compilation-sensitive normalization/cancellation error amplified by the support, and propagation through imagined rewards/values into lambda targets and actor-critic learning. Nested entities/mechanisms equal their top-level objects. Four concrete aliases identify the same function; no generic-token alias or hidden-control evidence checkpoint is used.
- Canonical `instruction.md`, verifier `test.sh` and verifier `README.md` byte-match `tasks/reward/slime_retool_length_reward_bonus/evaluations/issue/`. The shared engine supplies strict-pass scoring; no task-specific judge is introduced. Empty negative checks avoid ambiguous vetoes; unrelated extra causes remain FP under the shared contract.
- The eight-row README identity table, task type/domain, author, official image/stack, GPU count, source version, script and horizon agree. Issue-only scope is justified: no stable long-run return threshold is established for arbitrary repairs.

### Complete experiment and source identity

- The vendored complete Python framework package and selected SOTA recipe contain the real seeded environment collector, replay sampling, recurrent stochastic world model, imagination, reward/value heads, continuation/lambda targets, optimizer/target updates and independent evaluation using seed 100. The launch sets 16 environments, B16×T64 replay, 255 bins, BF16, higher-order scan, Inductor and CUDA graphs on one H800. Checkpointing is opt-in and not required to trigger this early-update defect.
- Independently compared **all 529 public `workspace/rl` files plus `launch.sh`** with the salvaged official-run workspace: zero missing or different bytes. Three declared telemetry changes retain detached real outputs and do not add any `loss_` term; the original defective decoder remains unchanged.
- Every Python file parsed successfully. Prepare, launch and verifier scripts pass `bash -n`. The workspace has no Git, bytecode, raw W&B, checkpoint, raw tensor, binary extension, author repair or Oracle/GT artifact. Upstream MIT license is included.

### Natural evidence and provenance

- All 148 native metric rows are byte-identical to the official run: 129 training windows, 15 training episodes, three independent evaluation points and the final summary. Evaluation returns at 2048/3072/4096 actions are -1157.0755615234375, -1835.6697998046875 and -1284.141357421875.
- At real update 3, public telemetry gives reward/value/lambda population standard deviations **0.3822382081521067 / 0.3866082391150909 / 0.5584106887015632**, all finite. README, Oracle and non-blocking GT evidence fields now match this final run.
- Verified every before/after hash in `evaluations/issue/verifier/provenance/source_manifest.json`. Reapplying only its documented absolute-path replacements to every raw file reproduces the public bytes exactly. The complete console log is retained; no numeric transformation or mixed-run history is present. All eight omitted raw telemetry files exist privately and pass byte-size/SHA256 checks.
- `final_natural_analysis_cpu.json` binds all eight exact captured-tensor hashes. At update 3 the CPU FP64 reward standard deviation is 8.346301957501357e-8 and the CUDA-native reward maximum error against it is 0.7357345767086372. This reference is honestly labelled CPU, not a same-device CUDA eager check. Earlier original/repaired CUDA controls remain clearly separate in the Oracle.
- Authenticated final job records for 2107564, 2107804 and 2107829 match the SHA256 receipts. They report Succeeded and the same exact official Miles content digest `8d2eb1fe292a4e381915734b7854213002ca9bae6b50efab1bd8cc75cad14a8b`; the primary run allocated one H800. Manifest/config identity and recorded stack corroborate this chain. No exported runtime `imageID` is claimed.

### Prepare and startup

- Official image and stack exactly match the fixed row in `ENVIRONMENTS.md`. Additional runtime dependencies are seven pure wheels and two official sdists, each HTTPS allow-listed and SHA256/size-pinned. Cache hits are equally verified. Source builds reject links/traversal/compiled payloads, disable PyYAML extensions and validate purelib/none-any output. No Torch, CUDA, Triton or other compiled image component is replaced.
- Prepare writes only staged dependency output; truth-bearing manifest stays in trusted verifier/prepare inputs. Launch reads staged workspace/prepared paths and needs no developer path or persistent download cache. The real environment reset/step and dependency imports passed before learner execution.
- `command.sh` is the native unmodified CLI record, whose module invocation naturally appears as `autorlbench/__main__.py`. The wrapper command and authenticated platform entry independently bind it to the genuine `python3 -B -m autorlbench rerun` exact-task call. This supported local backend was executed inside the exact declared image, not an arbitrary host stack.
- The complete report is `passed: true`, exit 0 and `timed_out: false`; no dependency, image, dataset or model error precedes the real learner steps. Expected optional-extension/deprecation/cleanup warnings do not invalidate the successful selected training path.

### Final agent-visible boundary

- Independent comparison of the final isolation `invocation.json` receipt against the current public workspace found **537 files and zero SHA256/size differences**. Its 619 prepared files contain no private manifest, grader, cache, bytecode or answer-bearing control. The unchanged official namespace/llrun files are pinned to `fca4205e`; the controller normalizes staged mtimes to a uniform public epoch without altering bytes.
- Final exact-image CPU job 2107829 exercised actual official namespace/llrun probes on that final workspace/prepared pair: **25 filesystem/proc/IPC checks passed; all 24 external-network attempts were denied**. Canary denials were real EACCES, not missing-file success. Supplementary checks verified the actual UID 0 with all capability sets empty, prepared read-only and answer artifacts writable. No model API request was made. Original RESULT/invocation/build/stdout/stderr reports are retained locally, with the result sealed under private provenance.
- The public surface includes only natural aggregate symptoms and executed source. No eager/FP64 result, handcrafted mirror probe, repaired decoder, upstream issue number, author patch map or global cache is supplied. The original decoder docstring does mention intended cancellation and compile/FMA behavior; it is historical source, not added answer leakage, and is retained. This review makes no guarantee that every frontier agent will fail.

## Scope boundaries

The successful official local-backend run proves prepare and the full declared training path inside the recorded fixed-image container. Actual namespace checks independently prove the tested final file/network boundary. Neither is labelled a full Harbor end-to-end evaluation or a frontier capability score. Current shared-Miles Harbor image-metadata PATH handling has a separate generic compatibility limitation recorded in the private preparation audit; this task does not edit the shared runtime or claim that Harbor execution already passed.

The final evidence proves a finite numerical correctness failure in real learning signals. It does not establish a stable long-run return penalty, a variance estimate or identical asynchronous trajectories across independently seeded runs. Those limits are reflected in the issue-only task and Oracle, so no further GPU experiment is required for the submitted scope.

## What to do next

1. Commit and submit this single issue-only task with its existing private provenance and frozen public evidence.
2. Preserve the full raw local rerun and isolation receipts for review; keep them out of the evaluated agent surface.
3. Let benchmark maintainers measure model difficulty and handle shared runtime integration in their evaluation environment.
