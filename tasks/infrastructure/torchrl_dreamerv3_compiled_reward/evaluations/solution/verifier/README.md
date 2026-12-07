# Numerical-health solution verifier

`test.sh` is copied verbatim from the shared solution scaffold. It invokes
`tests/grade_submission.py`; no LLM judge is used.

After the isolated fresh rerun stops, private source admission checks every
snapshot file and permits pure changes to existing stateless tensor computations
and thin wrappers, with existing signatures and module structure. Eligibility
is based on the pristine restricted tensor body, not a decoder name or suffix.
Optional function-local compiler decorators remain supported. Initialization,
support creation, projections, recurrent dynamics, activations, normalization,
RNG, encoding and objective functions remain protected. Baseline files are
pinned by SHA-256, with the production compiler-boundary exception below.
Unsupported production body/import changes and new Python helpers require
review; explicit IO, global mutation and input mutation remain integrity
failures. The grader
never imports the submitted module. It passes admitted definitions only to a
separate `python -I` CPU worker. This is a narrow repair contract, not a claim
that arbitrary Python AST validation is a general security sandbox.

The private pristine body inventory covers `rl/torchrl/modules/`. Additional admitted
utility changes are checked against their pristine outputs and VJPs across
supported dtypes, including symmetric transforms, identity wrappers and padding
utilities. These checks reject the tested degenerate alternatives; they do
not prove equivalence for arbitrary framework rewrites. The public repair
instruction retains the shared diagnosis/report protocol and only general
execution/integrity requirements. It does not disclose the numerical checks,
the stateless-body selection, a source location or a repair technique.

Decorator-only local compilation boundaries are accepted across the original
production `rl/torchrl/` Python tree, including stateful callers and nested
functions, when canonical AST hashes prove all bodies, signatures and other
decorators are unchanged. This route is checked separately from restricted
body edits and does not add an unknown utility to the numerical extractor.
The fixed launcher, observation path, budget and full-horizon checks remain;
the verifier does not prove unchanged compiler coverage or a particular speedup.
Other body rewrites still use bounded structural admission. Unsupported
production rewrites emit `infrastructure_errors` and
`requires_manual_review`; they receive no credit pending task-author review
and are not valid evidence that the agent failed to solve the task. Explicit
protected-file/evidence changes and unsafe effects remain integrity failures.

The fixed observation code records two actual posterior states across all 15
imagined steps, for rewards and next values, after **every real optimizer
update**. Those tensors are owned forward outputs from the full compiled
learner, copied after its optimizer update; compilation warmup does not count.
The grader checks exactly 2,049 consecutive records, the real action schedule,
4,096 final environment actions, and the three independent evaluations. It
rejects nonfinite logs/tensors, missing final artifacts and inconsistent tensor
receipts. Hashes bind observations to captures; source admission is what
prevents a candidate from replacing the observation producer.

For each update, an independent FP64 reference evaluates the expectation on the
actual captured logits/support. Stable `expm1` differences preserve cancellation;
80-digit Decimal independently audits selected natural rows and every auxiliary
semantic case. An output passes when
`abs(actual-reference) <= 2e-5 + 5e-5*abs(reference)` for every sampled element.
This is sampled numerical health across every update, not an exhaustive check
of all training tensors. A failed required update rejects the run.

The metric is `verified_optimizer_updates`: naturally 0 before training and
at most 2,049 after the fixed horizon. `score_mode=final`; its threshold is
2,048.5, meaning all 2,049 integer-counted updates must pass. No later success
can cancel an earlier correctness failure. A separate general API suite checks
nonzero and nonuniform logits, odd/even and non-antisymmetric supports, output
shape/dtype/device, input integrity and analytic VJPs. It rejects constant-zero
and detached-gradient implementations and accepts distinct correct algorithms.

The acceptance contract does not require improved episodic return. Calibration
runs and exact observed margins are preserved under `calibration/`; the task
README states the number of runs per implementation and their limitations.
The worker timeout is 600 seconds in addition to the 3,600-second training
budget. The verifier writes `metrics.json` and `result.json`, and fails closed
on absent source, invalid captures, admission errors or worker failure.
