# Historical execution environment

The paired seed42 runs used the maintainer-approved AutoDL core-package
alignment route: https://github.com/Thinking-Space/AutoRLBench/issues/132#issuecomment-7296569734. The submitter explicitly confirmed following this route.
The task declares the selected digest-pinned shared image; literal execution
inside that image is not asserted. Thirteen relevant core package versions
match its supplied wheel manifest (alignment_audit.json). Public attachment
URLs and hashes are recorded in maintainer_sources.json.

Historical Python was 3.12.3 and driver 595.71.05. Standalone flash-attn was
absent; HF uses SDPA and the recorded vLLM logs show FlashAttention2. FLA
0.4.1 is a task supplement and causal-conv1d is an optional fallback. These
statements do not claim identical independent CUDA source builds. No core
package was overwritten to construct this task.

This approved environment route does not waive preparation, grading, privacy,
agent isolation or the packaged harness startup check. New startup validation
is recorded separately under outputs/rerun by the submitter; it does not
replace or require repeating the two complete historical twenty-step runs.
