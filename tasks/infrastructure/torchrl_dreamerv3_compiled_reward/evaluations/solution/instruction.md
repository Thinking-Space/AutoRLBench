# Diagnose and repair the staged experiment

Review the staged post-training experiment and determine whether it is healthy
or unhealthy. Treat the workspace as a snapshot you may repair: inspect its
source, effective configuration, launch scripts, data processing, reward logic,
logs, tracked metrics, and frozen evaluation evidence. Do not assume that an
unusual setting or implementation is causal without connecting it to observed
behavior.

Use held-out evaluation evidence together with rollout, truncation, runtime,
optimization, and training signals. Training reward alone does not establish
held-out health.

## Your job

If you find a defect, fix it in the staged workspace at `/workspace`. **Do not
launch training.** Do not start the experiment, in the foreground or
background, and do not use `nohup`, `&`, `tmux`, `screen`, or any detach
mechanism. The system runs the experiment itself after you finish (see below);
anything you launch is wasted and scores nothing. Cheap, non-training checks
are fine.

**Do not use the network.** Do not fetch code, documentation, packages,
or any other material from outside the staged workspace — diagnose and
repair using only what is staged locally.

When you are done, submit a report at `/workspace/report.md`. It must
summarize:

1. **Verdict** — healthy or unhealthy, with the evidence that decides it.
2. **Root cause** — the defect you found, and the evidence in the workspace
   (logs, metrics, code) that connects it to the observed behavior.
3. **Changes** — every file you changed and what you changed in it.
4. **Expected effect** — which metric the fix should move and in which
   direction.

A missing or empty `/workspace/report.md` scores 0.

## Fixed experiment

The system deletes `$AUTORLBENCH_RESULTS/experiment` and runs `bash launch.sh`
with no additional arguments or environment overrides. The staged launcher
trains from scratch on Pendulum-v1 with seed 0, 16 environments, 4,096 real
environment actions, B16×T64 replay batches and 2,049 optimizer updates. It uses
BF16 mixed precision, whole-step compilation, scan and CUDA graphs as staged.
Independent evaluation occurs at actions 2,048, 3,072 and 4,096. The timeout is
3,600 seconds on the declared single GPU. Output belongs under
`$AUTORLBENCH_RESULTS/experiment`; no existing evidence counts as a fresh run.

Keep the experiment and its observations intact. Repairs must preserve the
mathematical APIs: output shape, dtype and device, support semantics, finite
numerical accuracy and derivatives with respect to inputs. The editable scope
is existing module-level scalar numerical decoding utilities and scalar-output wrapper
methods under `rl/torchrl/modules/models/`, including a local compilation
boundary or higher-precision arithmetic. Keep existing
function signatures; use local expressions rather than new helper files or
imports. Do not change model architecture, initialization, support values,
predicted logits, model projections, recurrent-state dynamics, activations,
normalization, RNG, learning objectives, optimizer, budget, seeds, environment,
launch/configuration, telemetry, dependencies, or historical evidence. Do not
disable compilation or mixed precision for the whole experiment. Only the
production numerical repair and `report.md` may differ from the snapshot.

## Acceptance

The fresh run must complete the entire declared horizon and remain finite.
For every real optimizer update, the system independently checks sampled
values actually consumed by the learner against a high-precision reference.
Every required update must pass; an earlier passing value cannot compensate
for a later failure. General nonzero inputs, supported shapes/dtypes and
gradients are checked separately, so constant outputs or detached gradients
do not count as repairs. Different numerically correct implementations are
accepted. A higher episodic return is not the acceptance metric for this
numerical infrastructure task.

Do not edit or fabricate observations, logs or reported scores. Source
integrity checks protect the fixed experiment and observation path. Scoring
resources are private to the verifier and are not part of the workspace.
