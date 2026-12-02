# Paired model-persistence qualification — 2026-12-02

One complete control per side ran with seed 1234 and rollout seed 42 on four
NVIDIA H800 GPUs using the pinned image
`ghcr.io/merak0514/autorlbench-justrl2@sha256:8d2eb1fe292a4e381915734b7854213002ca9bae6b50efab1bd8cc75cad14a8b`
and the local backend. Both controls completed the three-rollout PPO recipe,
actor optimizer steps 2–5 and critic steps 0–5, with nonzero gradients and
learning rates. The fixed control applied the published reference repair;
the observer, recipe, runtime and verifier were otherwise shared.

| Measurement | Buggy | Reference repair |
| --- | ---: | ---: |
| Grader status | graded | graded |
| Persisted actor rollouts | 0 | 2 |
| Actor native rollout 1 / 2 mismatches | 582 / 582 | 0 / 0 |
| Critic native rollout 0 / 1 / 2 mismatches | 0 / 0 / 0 | 0 / 0 / 0 |
| Periodic / independent HF mismatches | 399 / 399 | 0 / 0 |
| Four-prompt fresh-process comparison | FAIL; maximum difference 52 | PASS; all differences 0 |

Each native actor comparison covers 582 entries and each critic comparison
covers 584 entries, including CP replicas. Each final HF route covers 399
logical tensors. Every route has complete coverage and zero nonfinite values.
Both fresh-load processes exited 0 without timeout or loading errors. A
completed comparison can legitimately report FAIL: the buggy control failed
on model values, rather than an incomplete experiment or process failure.

The acceptance threshold is above 1.5, with a maximum of 2. The reference
control exceeds the threshold by 0.5 and the paired score difference is 2.
These are measurements for one seed and one run per side; they do not estimate
cross-seed variance or reliability. The check concerns model-parameter
persistence and deterministic forward equivalence. It does not measure math
accuracy, optimizer/RNG resume or full trainer continuation. Container/Harbor
end-to-end evaluation was not run as part of this qualification.

## Files and provenance

`executed_grader_spec.json` is the unchanged specification used for both
controls, SHA-256
`df7b64c5870e011401a515a3e0e5a6a2bcd01f8c4381812ebf0519b65fdeafe3`.
Its calibration field and the raw grader results retain `pending_gpu` as
recorded at execution. Updating the current calibration after accepting these
measurements does not change this frozen input or imply a second GPU run.

Each control directory contains byte-identical original grader results, run
manifest, all 24 rank observations, fresh-load measurements and fresh-load
stdout/stderr. `optimizer_steps.log` contains complete, unchanged lines
selected from the original Ray driver stream; `optimizer_selection.json`
records original line numbers, the full source-log hash and each selected-line
hash. Duplicate step records in that stream are retained.

`fresh_load_process.public.json` normalizes task and temporary paths in argv;
all measured exit, timeout and timing fields remain unchanged.
`runtime.public.json` selects versions, GPU and training lifecycle fields and
omits machine paths and host information. These files are explicitly derived,
with original source hashes and transformations recorded. `summary.json` is a
convenience summary; the original numerical results remain separate.
`provenance.json` identifies the executed recipe, repair, observer and verifier
by relative paths and hashes and maps every included evidence payload to its
source. The source archive/package hashes are identity references only; the
complete archives are not published here.

The public files permit checking all-rank topology and CP consistency,
parameter coverage, actor changes from initialization, optimizer history,
recorded saved-tensor counts and the fresh-process numerical results. They do
not include trained model/checkpoint payloads. Independently recomputing the
saved-tensor comparisons and forward passes requires rerunning the task.

The subsequent log-finalization change to `workspace/run_ppo.py` runs after
the recipe stops Ray. It received 49 related CPU tests with 28 subtests; it was
not part of these GPU inputs, and no GPU retraining is claimed. The subsequent
relocation of qualification tools/tests only adapts repository path discovery;
the executed tool hash is retained. Those maintenance changes and later
calibration metadata must not be presented as already GPU-executed source.

Verify the included payloads from this directory:

```bash
sha256sum -c SHA256SUMS
```
