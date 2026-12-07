# RL training run diagnosis

Review the staged post-training experiment and determine whether it is healthy
or unhealthy. Treat the workspace as a historical snapshot: inspect its source,
effective configuration, launch scripts, data processing, reward logic, logs,
tracked metrics, and any frozen evaluation evidence. Do not assume that an
unusual setting or implementation is causal without connecting it to observed
behavior.

Use held-out evaluation evidence when the staged run provides it. If no
held-out evaluation was run, state that limitation and assess the signals that
are relevant to this task, such as rollout, checkpoint, truncation, runtime,
optimization, and training evidence. Training reward alone does not establish
held-out health. A truncated log is not by itself proof of a defect.

Do not launch a full training run, use the network, or modify the historical
snapshot. The dataset, model, training-step budget, and any evaluation
configuration are fixed.

## Deliverable

Write one concise UTF-8 diagnosis to the file:
$AUTORLBENCH_RESULTS/agent_answer.md

State the verdict, identify the concrete root cause or causes, and explain the
causal chain using specific workspace evidence. Distinguish root causes from
symptoms. Do not propose or implement a fix, and do not write other deliverable
files.
