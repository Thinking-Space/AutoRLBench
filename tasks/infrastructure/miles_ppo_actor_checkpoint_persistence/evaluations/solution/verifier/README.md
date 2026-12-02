# Model persistence verifier

The rerun stages a public, read-only observation helper from `prepared/observation`.
It captures the actor's initial CPU backup, then actual live actor/critic GPU
parameters immediately after training returns and before the driver offloads
them. Captures hash all tensor bytes, retaining all ranks and CP replicas. The
helper does not restore parameters, add a collective, or change RNG state.

After the candidate process has exited, the private verifier checks the frozen
source inventory and pins, seed/topology/budget, successful launcher, actual
driver argv and nonzero-gradient optimizer history. It requires complete,
consistent rank observations with NORMAL training outcomes and actor parameter
changes from initialization. It independently verifies all pinned model/data
bytes and reads the new native DCP/HF files, comparing all model tensors with
the pre-offload trained observations. Model DCP metadata uses a restricted
class allowlist; tensor payloads use weights-only loading. Optimizer/common
pickle state is not loaded.

Required paths: actor native snapshots 1/2, critic native snapshots 0/1/2,
periodic HF snapshot 2 and independent HF export 2. The native snapshot is
converted using a private fixed Qwen converter. A separate interpreter loads
that conversion and the independently recorded trained reference and compares
four deterministic math-prompt forward passes with math SDPA and fixed numeric
tolerances. This is an equivalence check, not an accuracy threshold.

The metric `persisted_actor_rollouts` ranges from 0 to 2; passing requires both
snapshots plus every required side condition. `metrics.status=graded` means a
complete, interpretable measurement, including legitimate tensor mismatches.
`invalid` and `infrastructure_error` must not qualify a buggy negative control.
`--replay` is an explicit author-only mode which skips stage source pins but
retains observation, training and independently read saved-tensor requirements.

Production repairs may change `actor.py` and `train.py`; other Python production
files, the launcher, parameter enumeration, conversion and observation code are
pinned. Tests may be edited. The private spec checks the source inventory to
reject added shadow modules. Accepted equivalent repairs include restoring
before save/export or an equivalent driver lifecycle correction which preserves
the declared offload and all export behaviors. An incomplete native-only repair
does not pass.

The public observer and candidate training share a process. This design checks
ordinary and behaviorally invalid repairs; it does not prove resistance to
arbitrary deliberately malicious Python that forges both observations and
training artifacts. It should not be described as an independent hardware
attestation. A reviewed source diff and proper stage isolation remain required.

**Paired author GPU qualification:** on December 2, 2026, the observer, reader
and fresh-load path ran together in the pinned official image on four H800
GPUs. One run per arm measured buggy=0 and reference=2 with valid `graded`
results, completed optimization and no timeout. The threshold is above 1.5;
the measured margins are 1.5 below and 0.5 above. This is a single-seed result,
not a variance estimate or an agent trial. See the
[executed spec and evidence](../oracle/qualification/2026-12-02/README.md).

The current runner additionally omits diagnostic symlinks after training, and
its source pin reflects that CPU-tested log finalization change. The historical
executed spec remains unchanged. Full-size container transfer performance is
separate from the measured model-persistence result.
