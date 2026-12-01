# PPO actor checkpoint persistence after offload

Training Qwen/Qwen3-4B with PPO on DAPO-Math-17k completes three rollouts, but the saved actor has zero model weights and produces repeated exclamation marks after independent loading.

| | |
| --- | --- |
| **Author** | 孙鹏祺(Pengqi Sun) |
| **Affiliation** | THUNLP |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `checkpoint-persistence` `offload` `issue-only` |
| **Framework** | Miles v0.1.1, Megatron f148a32b4385b758b66a77c9c3ad1641f1295d4b, PPO |
| **Run time** | 14 minutes 14 seconds with model conversion already prepared |
| **Resources** | 4 × NVIDIA H800 (80 GB per GPU) |

## Difficulty

The recorded run completes four actor optimizer updates (steps 2–5; gradient norms 0.4018–0.5715) and six critic updates (steps 0–5). Rollout 0 is expected critic-only warmup. Online rewards at rollouts 1 and 2 are 0.59375 and 0.6875, so neither missing actor optimization nor zero rewards explains the saved model's failure. TP1/PP2/CP2 and training offload are expected recipe settings.

An independent process in the declared image reads the final checkpoint: all 399 converted actor tensors are finite and zero, while all 292 native critic model tensors are finite and nonzero. Transformers loads the actor without missing, unexpected or mismatched keys, but each of four GSM8K test prompts produces 512 copies of token 0 (`!`) with final-position logits standard deviation 0. The diagnosis requires distinguishing storage rematerialization from restoration of trained parameter values.

## Reference solution

- **issue**: Trace `train.py`, `MegatronTrainRayActor.save_model`, `_switch_model`, and the post-update `weights_backuper.backup("actor")`. The offloaded actor has valid trained weights in its host backup, but onload only rematerializes storage; serialization does not restore that backup. Independent `export_hf` has the same omission. Explain the actor/critic backup distinction and support the cause with source and recorded evidence.

The paired control restores the available actor backup before persistence, leaving the existing critic and no-backup paths unchanged. It produces 399 finite, nonzero actor tensors, 318 changed from initialization, and terminating generations. An independent paired diagnostic across native, periodic-HF and independent-HF paths finds buggy `saved=live≠host` and fixed `saved=live=host`. Both arms use the same model, data, seeds, topology, budget and runtime adaptations; these controls and the repair are outside the agent workspace.

Issue-only: no repeated-run held-out outcome threshold has been calibrated for arbitrary correct repairs. Parameter-content and four-prompt checks do not establish learning gains, benchmark accuracy, critic functional equivalence or full optimizer/RNG/trainer resume.

## Verification

- **issue**: The unchanged shared instruction and judge compare `agent_answer.md` with the hidden oracle, weighted verdict/root-cause/evidence = 0.2/0.6/0.2. Strict passing requires verdict=1, root cause>0.8 and evidence>0.8. No Solution tier is included.

Full training logs, all ten optimizer metric records, offline W&B text logs and independent artifact-check commands/results are frozen under `workspace/outputs/recorded-run/`. Raw W&B streams are retained separately from the runtime workspace. The separately labeled earlier CPU audit sampled only small tensors; the later full-content and generation checks are separate evidence. Portable checks for a new run are provided by `workspace/replay_artifact_checks.py`.

Preparation verifies pinned model/data assets and stages matching Megatron Python source without replacing the image's compiled Torch/CUDA stack. The recipe uses seed 1234, rollout seed 42, three rollouts and save interval 1, with no held-out evaluation interval. Training uses fused attention, disabled gradient-accumulation fusion and explicit Ray resource limits in both research arms. No model weights or checkpoints are shipped. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset attribution and [private provenance](evaluations/issue/verifier/provenance/source_manifest.json) for provenance.

```bash
python3 -m autorlbench validate tasks/infrastructure/miles_ppo_actor_checkpoint_persistence
python3 -m autorlbench rerun tasks/infrastructure/miles_ppo_actor_checkpoint_persistence
```

The exact packaged CLI ran inside the digest-pinned official image on four H800 GPUs using `--backend local`: prepare and training exited 0, all three rollouts completed, and all five replay stages passed against the newly generated checkpoints. This run independently reproduced the zero actor tensors, nonzero critic tensors and four degenerate generations. Default Docker stage isolation remains untested. Current Harbor integration is blocked by the new harness PATH allowlist rejecting paths in the listed official image; a compatible upstream resolution and actual sandbox-denial check remain pending. Startup of the submitted launcher under the current harness remains pending; the recorded GPU execution predates its current path-handoff adapter.

An initial same-artifact generation comparison varied on one prompt. A deterministic follow-up using six fresh processes, math SDPA and disabled compilation matched exact tokens and initial-prompt logits hashes in all 20 prompt-pair comparisons. The four-prompt scope and simultaneous backend changes do not identify a specific kernel cause or prove general functional equivalence.

The platform stdout API returned unavailable; archived pod identity, entry hashes and timestamps were cross-checked against complete local CLI logs. Prepare retained four empty-stack notices after conversion; training retained a transient SGLang `/freeze_gc` connection refusal before server readiness. Both stages subsequently completed with exit 0. Original logs and the non-fatal events are preserved.
