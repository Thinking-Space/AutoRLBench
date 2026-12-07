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

## What the system will run

The system will run `bash train.sh` on two GPUs with Qwen3-1.7B, the supplied 32 catalog questions and four GRPO updates. Each update uses eight questions with two sampled completions per question. Greedy evaluation uses twelve separate questions before training and after step 4. Preserve the supplied data, reward function, sampling settings, optimizer, KL objective, training budget and observation code. You may repair the framework or its configuration.

The verifier uses the fresh rollouts, learner records and optimizer metrics under `$AUTORLBENCH_RESULTS/training` to reconstruct the declared GRPO objective independently. It checks each update's observed loss and the contribution of its sampled actions to the derivative with respect to their learner log probabilities. For this recipe, average over the active tokens within each response and then give each of the 16 responses equal weight. Preserve the native single-response microbatch reduction and its logging convention. A complete update counts when both the absolute loss error and the L1 error of those derivative contributions are at most 0.00001. At step 4, all four updates must count (`consistent_updates` above 3.5). Submit your findings and changes in `/workspace/report.md`.
