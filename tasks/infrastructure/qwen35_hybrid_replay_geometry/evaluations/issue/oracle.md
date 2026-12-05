# Canonical issue oracle

Expected verdict: **unhealthy**.

## Root cause

`replay_rl/admission.py::qualify` uses
`replay_rl/replay.py::full_sequence_logprobs` as a weight-identity check for
probabilities recorded during cached autoregressive rollout. That comparison
changes two variables at once: weights and execution geometry. It is therefore
not a valid synchronization gate for this hybrid policy.

The concrete divergence is in Qwen3.5's linear-attention layers. During
generation, prompt prefill takes the chunk path and singleton decode calls take
the cached path in `Qwen3_5GatedDeltaNet.forward`, whose state update uses
`recurrent_gated_delta_rule`. The admission replay passes the whole sequence
with no cache, so those layers use `chunk_gated_delta_rule`. In the declared
image's supported PyTorch fallback, a controlled layer-0 probe finds identical
convolution outputs across the two geometries but a `7.62939453125e-06`
chunk-versus-recurrent delta-state difference beginning at response position 2.
That difference propagates through the 24 linear-attention layers even though
every policy weight is identical. A separate full-model trace has exact
embeddings, first diverges in the first linear-attention layer, and measures
cached teacher forcing versus generation at only `5.4508447647094727e-05`,
below the gate tolerance.

A complete diagnosis must identify both the invalid full-sequence identity
check and the cached/full branch change inside the hybrid layers. Naming only
one earns partial root-cause credit. Raising the tolerance or removing the gate
does not repair weight-identity qualification.

## Observable impact

- `experiment_logs/observed/admission.json` records a synchronized-policy
  maximum absolute log-probability gap of `0.07155394554138184`, versus the
  unchanged `0.0002` threshold.
- `experiment_logs/observed/final.json` records two completed optimizer updates
  with finite nonzero gradients before admission aborts update 2.
- `experiment_logs/observed/rollouts/` contains three complete 4,096-token
  prompts and 256-token responses. All three emit the required final-answer
  marker, receive reward `1.0`, and complete generation before qualification.
- `experiment_logs/observed/events.jsonl` records two held-out evaluations and
  two optimizer steps before the failure occurs at replay qualification; both
  held-out exact-match values are `1.0`.

## Expected repair

Qualification must replay the frozen response with the same cache geometry as
rollout: prompt prefill with cache, then teacher-force each response token as a
singleton while carrying the returned state. The PPO loss may still use the
normal full-sequence learner path; the change is to the identity gate, not the
training objective.

## Attribution boundaries

The optional fast-path warning is not causal; the recorded image deliberately
uses the framework's supported fallback implementations. In that fallback the
controlled convolution outputs are identical, so convolution accumulation is
not the cause. The pinned workload, tokenizer, reward, and low-rank head remain
unchanged across rollout and replay. Sparse reward, failed generation, stale
checkpoints, or an optimizer bug cannot explain a gate failure after two
successful updates. General statements about floating-point noise are
insufficient without tying the mismatch to chunk-versus-recurrent state
updates and the misuse of full replay as an identity test.
