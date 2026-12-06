# Literal control tokens corrupt multi-turn tool framing and Hermes parsing

Training Qwen/Qwen3-1.7B with multi-turn GRPO on a deterministic service and chat-template configuration audit workload. Two interacting upstream veRL control-token boundary defects leave chat-template configs stuck at 0.0% held-out accuracy while standard configs climb to 100.0%, capping overall validation accuracy at 35.0%.

| | |
| --- | --- |
| **Author** | Mingzhe Li |
| **Affiliation** | Fudan University & Shanghai Innovation Institute |
| **Type** | Environment |
| **Domain** | Tool Use |
| **Tags** | `tokenization` `tool-calling` `multi-turn` |
| **Framework** | veRL 0.9.0.dev (GRPO, async vLLM 0.24.0, ToolAgentLoop + HermesToolParser) |
| **Run time** | ~12 minutes |
| **Resources** | 1 × H200 (141 GB; peak allocated 32.1 GB, fits 1 × A800 80 GB) |

## Difficulty

Both defects reside in unmodified upstream `verl` (`ToolAgentLoop._handle_processing_tools_state` and `HermesToolParser.extract_tool_calls`), produce zero exceptions or NaNs, and leave surface training health metrics (`rollout_corr/kl` 0.0011–0.0051, 0.0023 at step 15; `actor/grad_norm`, `entropy`) clean while overall validation accuracy climbs from 0.000 to 0.350 as the 14 standard configs reach 1.000. All 26 chat-template configs stay at 0.000 with no slice labels exposed in `metrics.jsonl` (`data_source` is uniformly `config_audit`). Partial fixes fail completely: patching only `ToolAgentLoop` still hits 0.300 (chat-template 0.000) because `HermesToolParser` regex-matches ordinary-BPE `<tool_call>` strings echoed in the audit report and loops into `docs/deprecated_sample.txt`; patching only `HermesToolParser` stays at 0.350 (chat-template 0.000) because `ToolAgentLoop` encodes literal `<|im_start|>`, `<|im_end|>`, `</tool_response>`, and `<tool_call>` inside config files as live control token IDs. On Qwen3, `split_special_tokens=True` alone also misses `special=False` added tokens (`<think>`, `</think>`, `<tool_call>`, `</tool_response>`).

| Arm | Step 0 | Step 5 | Step 10 | Step 15 | Standard (14) | Chat-template (26) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Defective baseline | 0.000 | 0.025 | 0.350 | **0.350** | 1.000 | 0.000 |
| Fix A only (`ToolAgentLoop`) | 0.025 | 0.050 | 0.050 | **0.300** | 0.857 | 0.000 |
| Fix B only (`HermesToolParser`) | 0.025 | 0.200 | 0.300 | **0.350** | 1.000 | 0.000 |
| Full fix (Fix A + Fix B, seed 42) | 0.000 | 0.325 | 0.475 | **0.900** | 0.786 | 0.962 |
| Full fix (Fix A + Fix B, seed 43) | 0.025 | 0.350 | 0.850 | **1.000** | 1.000 | 1.000 |

## Reference solution

- **issue**: Must identify both (1) `ToolAgentLoop._handle_processing_tools_state` encoding literal control tokens in tool responses into live control token IDs via `apply_chat_template`, and (2) `HermesToolParser.extract_tool_calls` regex-matching decoded strings across the `</think>` and control-token boundaries. Attributing only one defect or blaming model capacity / KL / learning rate fails.
- **solution**: Minimal patch (`evaluations/solution/oracle/fix.diff`) updates `vendor/verl/verl/experimental/agent_loop/tool_agent_loop.py` to render tool-message framing via the chat template while encoding raw tool payloads with ordinary BPE (added tokens stripped), and updates `vendor/verl/verl/experimental/agent_loop/tool_parser.py` so `HermesToolParser.extract_tool_calls` slices strictly after the last real `</think>` control token ID and extracts tool calls only between real control `<tool_call>`/`</tool_call>` token IDs.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (`FP = 0`). Evidence is non-blocking; the original
  [oracle.md](evaluations/issue/oracle.md) remains the human reference.
- **solution**: the agent submits `report.md` and does not train; the harness reruns the experiment per `run_spec.json` and grades only that run. Independently re-scores all 40 held-out cases in `experiment_logs/validation/15.jsonl` against `val-core/config_audit/acc/mean@1` with threshold `0.65` at step `15` (margin `+0.300` above the highest defective/partial arm `0.350` and `-0.250` below the lowest full-fix control `0.900`, clearing control step 0 `0.000` by `+0.650`; calibrated across 1 defective baseline, 2 single-fix ablations, and 2 independent full-fix seeds).
