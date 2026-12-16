# Elementwise KL clipping drives OPSD teacher divergence

Qwen3.5-4B trained with on-policy privileged-context self-distillation (OPSD) on a HelpSteer3 preference pilot caps signed vocabulary-level KL terms, producing negative training loss while independent fixed-completion KL rises 15.007% after seven updates.

| | |
| --- | --- |
| **Author** | Le Liu (GitHub: MRLE) |
| **Affiliation** | Beijing Jiaotong University |
| **Type** | Configuration |
| **Domain** | General preference judging |
| **Tags** | `objective-clipping` `teacher-divergence` `self-distillation` |
| **Framework** | TRL 0.27.0 + vLLM 0.24.0; torch 2.11.0+cu130, Transformers 5.5.3, PEFT 0.19.1, FLA 0.4.1 |
| **Run time** | 1456.92 seconds (about 24.3 minutes), buggy run |
| **Resources** | 1 × NVIDIA RTX 4080 SUPER vGPU (32 GiB exposed) |

## Difficulty

The configured tau=1e-6 upper-caps each signed Teacher-weighted KL term
before the vocabulary sum. The custom derivative matches that surrogate,
so training completes seven finite nonzero updates while optimizing a biased
objective. Negative clipped loss alone does not diagnose a numerical crash.
The strongest longitudinal signal uses eight disjoint probe pairs and the
same initial completion tokens, scored with full uncapped vocabulary KL:

| Probe step | Buggy KL/token | Control KL/token |
| --- | ---: | ---: |
| 0 | 0.005950742460598311 | 0.005950742460598311 |
| 5 | 0.006384686851941284 | 0.005782086917018084 |
| 7 | 0.006843790322610913 | 0.005432553771456602 |

The buggy final increase is 15.007%; the matched control decreases 8.708%.
All seven buggy training losses are negative. Both arms use seed42, 56 update
pairs, BF16 base/compute with FP32 LoRA/Adam/KL, LoRA rank16, lr5e-6, and
the same seven-step budget and probes at 0/5/7. Only tau differs. The source
is official HelpSteer3 validation reused as a pilot; disjoint probe pairs
do not make this an official held-out accuracy benchmark. One run per side
supports these margins, not variance, accuracy decline or generalization.

The optional causal-conv1d fallback, broad fast-kernel warning, and the
cross-engine logprob diagnostic are distractors. The main gated-delta kernel
uses FLA and the recorded vLLM backend is FlashAttention2. Standalone
flash-attn is a distinct distribution and was absent in the historical venv.
Changing on-policy training KL is not a substitute for the frozen probe.

## Reference solution

- **issue**: identify objective.tau and the cap before vocabulary summation,
  explain the suppressed positive-term gradients and retained negative terms,
  and connect this to the independent KL drift. Slow kernels, absent updates,
  truncation alone or a generic precision problem are not the scored cause.
- **solution**: remove the per-entry cap, canonically setting tau=null.
  The mathematical implementation is fixed; repair its effective configuration.
  Preserve the model, data, Teacher privilege, full vocabulary, optimizer,
  precision, seed, horizon and fixed-completion probe definition.

## Verification

- **issue**: the shared LLM judge compares agent_answer.md with the hidden
  oracle using verdict/root cause/evidence weights 0.2/0.6/0.2. The shared
  implementation requires verdict_score=1 and root_cause_score and
  evidence_score each >0.8, in addition to the nominal weighted pass mark 0.8.
- **solution**: the agent submits report.md without training; the harness
  runs `bash launch.sh` per run_spec.json with a 5400-second budget. Only
  fresh experiment_logs are graded. Exactly seven real updates and probes
  0/5/7 are required. The final score is step0 minus step7 full-vocabulary
  probe KL/token, required >=0.0002. Buggy=-0.0008930478620126012,
  control=+0.0005181886891417091, step0=0; margins to threshold are
  0.0010930478620126012 and 0.0003181886891417091. This threshold is
  calibrated on one seed42 run per side. Source/data/configuration guards
  keep metric semantics fixed and reject earlier-only or over-horizon logs.

The packaged entrypoint was checked through two real optimizer updates and
then intentionally interrupted. Its fresh initial probe differs from the
historical run; a fresh seven-step outcome was not revalidated. The threshold
remains calibrated on the original matched pair described above.
