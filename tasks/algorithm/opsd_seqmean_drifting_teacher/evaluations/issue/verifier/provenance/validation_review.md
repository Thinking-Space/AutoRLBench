# Task validation: opsd_seqmean_drifting_teacher

## Verdict

**NOT READY**

## Summary

The candidate includes both issue diagnosis and solution repair. The clean matched 20-update comparison changes only window token normalization and teacher adapter context; each arm is one seed-42 run with no ablations. The solution's complete-run gates separate healthy initialization from a repair that remains stable through training.

Packaged startup evidence is under `outputs/rerun/opsd_seqmean_drifting_teacher/20261202-180145/`. Preparation passed; real updates 1 and 2 completed over 16 original rows with finite nonzero gradients and LoRA changes, followed by exit 0 with no timeout (`report.json`, `rerun.log`, `results/experiment_logs/run/metrics/`). The experiment stage took 707.17 seconds. Its source hashes match the candidate. `command.sh` records the harness-normalized invocation; the retained author controller script records the exact `python3 -m autorlbench rerun tasks/algorithm/opsd_seqmean_drifting_teacher --backend local` command.

The sole unresolved blocker is actual agent isolation proof. The local startup and CPU hygiene checks do not establish that proof.

## Findings

### BLOCKER

- `tasks/algorithm/opsd_seqmean_drifting_teacher/evaluations/issue/verifier/provenance/isolation_preflight.json:11`: AutoDL rejects `unshare --user --map-root-user --mount --net true` with `Operation not permitted`. The local Docker client has no running daemon. No actual agent UID/mount/environment/network-denial probe was run. `skills/validate-task/SKILL.md:196` requires exercising sandbox denial with the actual agent UID and final network policy, including private files, peer process environments, public source hosts and external IPs. Run those probes in a compatible isolated runtime with this candidate and its final prepared inputs; retain the verifiable report. Do not replace this requirement with offline flags or local rerun success.

### MAJOR

- None outstanding. The AutoDL core-package alignment route is explicitly maintainer-approved in issue #132 and recorded in `ENVIRONMENT_ACCEPTANCE.md`; literal image execution is not claimed. Stability is graded after a mandatory complete 20-update run, following the user's solution-tier decision, rather than requiring improvement over an already healthy step 0.

### MINOR

- None outstanding. Additional CPU inspection initially ran out of disk while detaching model hard links. Both prepare passes had succeeded. After verifying all 14 files against the preserved original and confirming the author checks had exited, only the two unused staged model copies were removed, reclaiming 9,342,947,328 bytes. Original assets, source, logs, metrics, adapters and checkpoints remain. The repeat and full hygiene check then passed; README now states the storage budget. The initial failure and cleanup receipts remain available.

### QUESTIONS

- The canonical issue judge was checked with API-free scoring fixtures only; no live LLM-judge call or diagnosis-quality assessment was made. Evaluation still needs the standard private judge credentials. This is a stated validation limit, separate from the isolation blocker.

## Checks completed

- Packaged validator: `ok: true`, no issues; both tiers present.
- All four issue scaffolding files and the solution test.sh are byte-identical to the canonical task.
- All 20 supplied metric files and 5 held-out probe files retain the original bytes. First/middle/last rollout samples and full training/worker logs are retained; weights, checkpoints, bytecode, Git and bulk samples are not committed.
- The scientific trainer and rollout coordinator remain AST-equivalent to the recorded run; model, scoring and worker sources are preserved. Portability adaptations and before/after hashes are private.
- Exact pinned model/data/wheels verified. Both 160-row training and 32-row held-out token files rebuild byte-for-byte. Two CPU-only prepare passes preserve the entire 337-file inventory and bytes; the official finalizer preserves those bytes, normalizes all timestamps and rejects private artifacts. Prepared env contains no private paths.
- Grader replay: supplied outcome fails, control passes. Missing final step, startup-only evidence, over-horizon steps, changed metric code, old sequence denominator, inconsistent probe arithmetic and absent report fail. The final restored control passes.
- The solution checks 20 actual updates, original row/prompt/seed identities, adapter refresh, exit receipts, all five probes and late/final stability. A two-update startup never passes the solution grade.
- Root-cause partial credit and one-run-per-side limits are documented. No claim of factor-wise necessity, variance or general judging-accuracy improvement is made.
- Environment receipts preserve 13 core matches and pip freeze/check output. The four pre-existing pip-check findings are declared in the image-alignment record; no base environment upgrade was performed.
- Schema, Python parsing, shell syntax and visible-surface privacy scans pass. No external judge upload, push, PR or public message occurred.

## What to do next

1. Exercise actual agent filesystem/process-environment/network denial in a supported isolated runtime and retain proof. This does not require repeating the two scientific arms.
2. The user authorized pushing this concrete sanitized candidate to their fork on 2026-12-02 and will open the PR themselves. This authorization does not change the unresolved isolation verdict.
3. Once the isolation blocker is resolved, update this verdict. Keep the fork branch and PR description explicit about any checks still unverified; do not create a PR on the user’s behalf.

## Scope limits

The portable package was checked through two real updates, not another complete 20-update experiment. Its full-budget calibration comes from the recorded matched arms and offline replay. Literal shared-image execution, actual agent isolation and a live LLM judge were not established by local startup. The original failed network preparation attempt is retained under `outputs/rerun/opsd_seqmean_drifting_teacher/20261202-175226/`; it never reached GPU training.
