# Canonical issue oracle

Expected verdict: **unhealthy**.

The root cause is established from the Miles source and the production-only control diff in `miles/backends/megatron_utils/actor.py`. Frozen official-image evidence includes complete saved model tensor reading and an independent held-out generation probe. A full-model saved/live comparison of this original run and complete trainer resume remain unmeasured. Do not require unmeasured claims from an agent.

## Root cause

- `train.py` save lifecycle and `miles/backends/megatron_utils/actor.py::MegatronTrainRayActor.save_model` (also relevant to independent `export_hf`):
  - kind: lifecycle / symbol.
  - observed: after colocated PPO training, the actor's valid post-update weights are backed up under the `actor` tag. The actor is offloaded. Before saving, the PPO driver calls onload, which rematerializes parameter storage; parameter-buffer CPU backup is disabled for this actor path. `save_model` immediately serializes the module without restoring the authoritative actor backup. Waking storage therefore does not establish valid trained values. Independent HF export lacks the same restoration when called in this state.
  - expected: serialization must read valid current actor values. Restore the existing actor backup through `_switch_model("actor")` before serialization when the actor is offloaded with an available weight backup, or provide an equivalent correct lifecycle/backup design. The critic and configurations without such a backup must retain their correct behavior. Naming a particular helper invented by the control patch is not required.

This is one persistence-lifecycle cause. Naming only zero norms without explaining rematerialization versus weight restoration is insufficient attribution. The agent need not implement or propose a fix.

`miles/utils/arguments.py` sets `disable_param_buffers_cpu_backup=True` when training offload is enabled. `miles/ray/specs/train.py::compute_critic_args` sets it back to `False` for the critic. This role difference explains why critic samples can remain valid while the actor samples are zero. `wake_up` calls `torch_memory_saver.resume`; `_switch_model` restores a tagged backup. These operations have different semantics.

## Observable impact

- `outputs/recorded-run/train.log` and `training_metrics.json` show three rollouts, four actor updates with nonzero gradients, six critic updates, and completed checkpoints. Actor updates are logged with aggregate train steps 2, 3, 4, 5; they are four real optimizer updates, not six actor updates.
- Rollout 1 reward 0.59375; rollout 2 reward 0.6875. The corresponding truncation fractions are 0.40625 and 0.3125. These online metrics do not establish saved-model health.
- `outputs/recorded-run/checkpoint_observations.json` is a local CPU artifact audit of the official-image run. The sampled final actor tensors `decoder.final_layernorm.weight`, `decoder.layers.self_attention.q_layernorm.weight`, and `decoder.layers.self_attention.k_layernorm.weight` contain 0 nonzero elements. Their corresponding critic tensors contain 2560, 4608, and 4608 nonzero elements. Optimizer counters are actor 4, critic 6.
- `outputs/recorded-run/artifact-checks/actor_content.json` was read in the pinned official image using Torch DCP and the unchanged Miles Qwen converter. All 399 converted actor tensors are finite and have zero nonzero elements; this includes the duplicated tied output embedding. `initial_comparison.json` verifies complete key/shape/dtype coverage against the pinned initial model. `critic_content.json` reports all 292 native critic tensors finite and nonzero, with 4,022,470,657 nonzero elements.
- `outputs/recorded-run/artifact-checks/functional.json` records independent Transformers loading without missing, unexpected or mismatched keys. Each of four natural GSM8K test prompts yields 512 token-0 exclamation marks and logit standard deviation 0, hitting the limit. This directly shows a degenerate saved policy on the measured prompts; it is not a benchmark accuracy estimate.
- These independent model-content and generation checks do not measure the original run's saved/live equality, optimizer tensor correctness or complete trainer resume. The earlier sampled CPU audit alone does not establish the later full-content result.

## Trigger conditions

- The upstream Qwen3-4B PPO recipe with a colocated actor and critic, offload enabled, TP1/PP2/CP2, critic warmup 1, and save interval 1.
- Actor training at rollouts 1 and 2 followed by actor offload/onload and persistence. Rollout 0 is critic warmup and intentionally has no actor checkpoint.
- The adapter preserves the training recipe while using the official image, matching Megatron Python source, cuDNN fused attention, no gradient-accumulation fusion, short Ray temporary paths, and explicit Ray CPU/object-store limits.

## Incorrect attributions

- "The actor never trains" or "zero rewards prevent learning": contradicted by optimizer counters, nonzero gradients, and online rollout rewards.
- "Warmup skipped a required actor update": warmup is expected and does not explain later saved actor tensors.
- "All actor checkpoint states, including optimizer state, are proved corrupt": the complete content audit concerns model tensors; optimizer tensor correctness and full resume were not measured.
- "The critic is proved fully correct": all saved critic model tensors were finite and nonzero, but critic functional health and saved/live parity were not established by that fact.
- Attention backend, TP/PP/CP choice, learning rate, KL coefficient, and truncation do not explain the specific missing restoration in the save lifecycle merely because their values look unusual.
