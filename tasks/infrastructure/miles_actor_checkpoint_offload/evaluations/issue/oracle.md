# Canonical issue oracle

Expected verdict: **unhealthy** (actor checkpoint integrity, not missing learning).

## Root cause

The defect is in workspace/framework/miles/miles/backends/megatron_utils/actor.py,
inside MegatronTrainRayActor.save_model. With training parameter offload enabled,
parameter-buffer CPU backup disabled, rematerialization from master weights disabled,
and the independent actor-weight backup enabled, the live actor model can be offloaded
when synchronous checkpoint serialization begins. The defective save path serializes the actor without first restoring it from
its authoritative CPU actor backup.

The expected behavior is to restore the actor weights into the live model before
serialization under that exact flag combination. The
matched control adds the conditional self._switch_model("actor") call before
serialization. The relevant change is preserved in verifier/provenance/fix.diff;
the agent is not given that diff.

## Observable impact

- At actor checkpoint iterations 1 and 2, decoder.final_layernorm.weight
  (2,560 elements) and embedding.word_embeddings.weight (389,283,840 elements)
  each have zero nonzero entries on disk. The corresponding base tensors are
  nonzero.
- In the author-side instrumented run, at both save entry and save input, all four ranks sample 18,560 values across
  290 tensors. At each probe and rank, the defective run has 18,560 nonzero
  reference-backup samples, zero nonzero live samples, and 18,560 mismatches.
  Thus the live actor is still offloaded when the serializer receives its input.
- Actor gradient norms are nonzero at both optimizer steps (approximately 0.4184
  and 0.6118). Critic gradients are also nonzero, and the inspected critic
  checkpoint tensors remain nonzero. This rules against the explanation that
  the actor never updated or that the critic checkpoint is the corrupted object.
- In the matched control, the save-entry probe still sees the offloaded actor,
  but the conditional restoration occurs before save input: at save input, all
  four ranks have 18,560 nonzero live samples and zero mismatches against the
  backup. Both inspected actor tensors are nonzero at checkpoint iterations 1
  and 2. This brackets the failure to the missing restoration between the two
  save probes.
- The evidence covers two full actor tensor keys and sampled live values; it
  does not claim that every model tensor was exhaustively inspected.

## Trigger conditions

Colocated PPO; offload_train enabled; parameter-buffer CPU backup disabled;
rematerialize_param_from_master_weight disabled; independent actor-weight backup
enabled; synchronous actor checkpoint save.

## Incorrect attributions

Do not attribute the zeroed checkpoint to absent actor optimization, zero actor
gradients, critic corruption, reward/data quality, or an out-of-memory failure.
The nonzero actor gradients and healthy inspected critic tensors contradict those
explanations. The defect is the missing actor-weight restoration on the checkpoint
save path, not a general failure of PPO training.

## Author-side diagnostic evidence

The agent workspace contains native training logs, per-step metrics, and individual checkpoint tensor statistics. Save-path probes, their original logs and summary, and the instrumented source diff are retained under `verifier/provenance/author_diagnostics/` for review, not delivered to the agent. The revised workspace removes the diagnostic hooks without applying the repair.
