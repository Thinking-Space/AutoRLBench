# PPO actor checkpoint persistence after offload

Training Qwen/Qwen3-4B with PPO on DAPO-Math-17k completes three rollouts, but the saved actor has zero model weights and produces repeated exclamation marks after independent loading.

| | |
| --- | --- |
| **Author** | 孙鹏祺(Pengqi Sun) |
| **Affiliation** | THUNLP |
| **Type** | Infrastructure |
| **Domain** | Math |
| **Tags** | `checkpoint-persistence` `offload` `issue` `solution` |
| **Framework** | Miles v0.1.1, Megatron f148a32b4385b758b66a77c9c3ad1641f1295d4b, PPO |
| **Run time** | About 20 minutes per arm including prepare/conversion; about 4 additional minutes for independent grading |
| **Resources** | 4 × NVIDIA H800 (80 GB per GPU) |

## Difficulty

The recorded run completes four actor optimizer updates (steps 2–5; gradient norms 0.4018–0.5715) and six critic updates (steps 0–5). Rollout 0 is expected critic-only warmup. Online rewards at rollouts 1 and 2 are 0.59375 and 0.6875, so neither missing actor optimization nor zero rewards explains the saved model's failure. TP1/PP2/CP2 and training offload are expected recipe settings.

An independent process in the declared image reads the final checkpoint: all 399 converted actor tensors are finite and zero, while all 292 native critic model tensors are finite and nonzero. Transformers loads the actor without missing, unexpected or mismatched keys, but each of four GSM8K test prompts produces 512 copies of token 0 (`!`) with final-position logits standard deviation 0. The diagnosis requires distinguishing storage rematerialization from restoration of trained parameter values.

## Reference solution

- **issue**: Trace `train.py`, `MegatronTrainRayActor.save_model`, `_switch_model`, and the post-update `weights_backuper.backup("actor")`. The offloaded actor has valid trained weights in its host backup, but onload only rematerializes storage; serialization does not restore that backup. Independent `export_hf` has the same omission. Explain the actor/critic backup distinction and support the cause with source and recorded evidence.

The paired control restores the available actor backup before persistence, leaving the existing critic and no-backup paths unchanged. It produces 399 finite, nonzero actor tensors, 318 changed from initialization, and terminating generations. An independent paired diagnostic across native, periodic-HF and independent-HF paths finds buggy `saved=live≠host` and fixed `saved=live=host`. Both arms use the same model, data, seeds, topology, budget and runtime adaptations; these controls and the repair are outside the agent workspace.

- **solution**: Repair production persistence behavior while retaining PPO updates, offload, actor/critic roles, topology and all native/HF save paths. The system reruns the same three-rollout experiment with public read-only observations. A private verifier compares new checkpoint tensors to actual trained GPU values recorded before offload, verifies parameter changes from initialization, checks critic snapshots, and independently reloads the actor for deterministic forward equivalence. Equivalent repairs in the actor or training driver are accepted.

On December 2, 2026, paired author controls in the pinned official image on four H800 GPUs completed the new observation, checkpoint-reader and fresh-load grading path: buggy scored 0 and the reference repair scored 2. Each arm used seed 1234 and rollout seed 42 once. These checks establish model-parameter persistence, not learning gains, benchmark accuracy or full optimizer/RNG/trainer resume. The [qualification evidence](evaluations/solution/oracle/qualification/2026-12-02/README.md) preserves the executed spec and measurements.

## Verification

- **issue**: The unchanged shared instruction and judge compare `agent_answer.md` with the hidden oracle, weighted verdict/root-cause/evidence = 0.2/0.6/0.2. Strict passing requires verdict=1, root cause>0.8 and evidence>0.8.
- **solution**: At final rollout 2, `persisted_actor_rollouts` must exceed 1.5 (maximum 2). Both actor snapshots must preserve the corresponding trained tensors; all three critic snapshots, the final periodic/independent HF exports and fresh-load equivalence must also pass. Initial score is 0 before the required updates. One qualified run per side measured buggy=0 and fixed=2, placing them 1.5 below and 0.5 above the threshold. This single-seed result supplies margins, not a variance estimate. See `evaluations/solution/verifier/README.md` for the source pins and trust boundary.

Full training logs, all ten optimizer metric records, offline W&B text logs and independent artifact-check commands/results are frozen under `workspace/outputs/recorded-run/`. Raw W&B streams are retained separately from the runtime workspace. The separately labeled earlier CPU audit sampled only small tensors; the later full-content and generation checks are separate evidence. Portable checks for a new run are provided by `workspace/replay_artifact_checks.py`.

Preparation verifies pinned model/data assets and stages matching Megatron Python source without replacing the image's compiled Torch/CUDA stack. The recipe uses seed 1234, rollout seed 42, three rollouts and save interval 1, with no held-out evaluation interval. Training uses fused attention, disabled gradient-accumulation fusion and explicit Ray resource limits in both research arms. No model weights or checkpoints are shipped. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) for dataset attribution and [private provenance](evaluations/issue/verifier/provenance/source_manifest.json) for provenance.

```bash
python3 -m autorlbench validate tasks/infrastructure/miles_ppo_actor_checkpoint_persistence
python3 -m autorlbench rerun tasks/infrastructure/miles_ppo_actor_checkpoint_persistence
```

The December 2 controls used the framework's local prepare/rerun path in the official image. Both arms finished actor optimizer steps 2–5 and critic steps 0–5 with nonzero gradients, with 24 complete rank observations per arm. The buggy actor native snapshots mismatched all 582 comparisons at each of rollouts 1 and 2; the repaired snapshots mismatched none. All three critic snapshots matched in both arms. Both final HF routes matched all 399 tensors only after repair. Independent fresh-process loading completed in both arms: the buggy maximum logits difference was 52, while all four repaired forward comparisons had difference 0. Native counts include CP replicas.

After GPU qualification, log finalization was adjusted to omit only nonessential W&B/Ray symlinks, recording their paths and targets in `log_export_omissions.json` without following them. Regular logs and model artifacts are preserved. CPU tests exercise the actual framework extractor and export validator; the executed GPU spec is preserved separately from the current runner pin. Each retained result tree was about 326 GB, so full-size container export throughput remains an integration check. No additional GPU training or agent trial is implied by these CPU checks.

On November 30, 2026, the packaged CLI ran inside the digest-pinned official image on four H800 GPUs using `--backend local`: prepare and training exited 0, all three rollouts completed, and all five replay stages passed against newly generated checkpoints. This historical run independently reproduced the zero actor tensors, nonzero critic tensors and four degenerate generations. The replay helper README records an earlier pending state; the five-stage replay subsequently completed on November 30.

On December 1, the submitted launcher passed the official validator and CLI rerun on AutoRLBench `fef6b81bb4d95315d469ec4cdbf982c181d1271b`, using the same pinned image and four H800 GPUs with `--backend local`. Preparation and all three rollouts completed with exit 0 and no timeout, including actor optimizer steps 2–5 and critic steps 0–5 with nonzero gradients. This run validates the current prepared-source path adapter; artifact replay was not repeated.

Independent checks on actual post-prepare inputs exercised the unmodified native namespace sandbox. All 2,340 original workspace files retained their bytes and modes, and a 3,559-entry runtime input audit found no hygiene violations. Native file and network denial probes passed, including controlled peer-process environment and direct IPv4/IPv6 checks; instruction, workspace and prepared-source reads, source/JSON analysis and CLI-version checks succeeded.

The accompanying framework change accepts the listed official image's PATH by removing only the exact `/root/.cargo/bin` prefix and allowing `/opt/sglang/bin`. Other path and environment-variable restrictions remain enforced. The image metadata, broker and verifier-environment test selection passed 67 tests and 35 subtests; two tests requiring an installed Harbor package were skipped. The exact digest-verified OCI configuration also passed the updated parser.

An initial same-artifact generation comparison varied on one prompt. A deterministic follow-up using six fresh processes, math SDPA and disabled compilation matched exact tokens and initial-prompt logits hashes in all 20 prompt-pair comparisons. The four-prompt scope and simultaneous backend changes do not identify a specific kernel cause or prove general functional equivalence.

The platform stdout API returned unavailable; archived pod identity, entry hashes and timestamps were cross-checked against complete local CLI logs. Prepare retained four empty-stack notices after conversion; training retained a transient SGLang `/freeze_gc` connection refusal before server readiness. Both stages subsequently completed with exit 0. Original logs and the non-fatal events are preserved.
