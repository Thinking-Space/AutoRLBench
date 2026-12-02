# Reference repair and qualification

`reference.patch` restores available actor weights before native/periodic HF
persistence and independent HF export. It leaves critic and configurations
without a suitable backup on their existing path. The patch is private author
material; it must never be staged into the agent workspace or prepared runtime.

Historical official-image evidence includes a matched three-rollout run per arm,
all-model artifact reads and a second three-route persistence diagnosis. These
support the cause and the repair. They did not use the new observer/grader and
do not calibrate its score automatically.

The metric counts actor rollout snapshots correctly persisted after
real actor updates: 0 before any specified update, maximum 2 after rollouts 1
and 2. Passing requires the full horizon (score above 1.5), all critic checks,
both final HF routes and independent fresh-load equivalence. The new-contract
author GPU calibration is **qualified**, with one run per arm in the pinned
official image on four H800 GPUs on December 2, 2026: buggy=0, reference=2.
The threshold margins are 1.5 below and 0.5 above. No cross-seed variance is
claimed. [Qualification evidence](qualification/2026-12-02/README.md) preserves
the executed spec, observer identities, raw measurements and source hashes;
its original `pending_gpu` metadata is retained as historical input identity.

Run `python3 tasks/infrastructure/miles_ppo_actor_checkpoint_persistence/evaluations/solution/oracle/tools/qualify_solution.py --help`
from the framework root; [tool instructions](tools/README.md) describe the
paired run and CPU checks.
Do not relax the verifier to make the reference pass. A failed tool invocation
or incomplete observation is not a valid failing-model control. Any changes to
the contract, observer, repair or reader require reviewed source pins and fresh
affected qualification runs. The post-GPU diagnostic-link finalizer changes
neither training nor model artifacts; its current runner pin and separate CPU
export checks are recorded without claiming another GPU run.

This tier grades model-parameter persistence. It does not establish improved
math accuracy, optimizer/RNG state restoration, or full trainer continuation.
