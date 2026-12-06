# Canonical issue oracle

Reconciled from the task's frozen evidence and calibrated 2x2 ablation runs.

Expected verdict: **unhealthy**.

## Root cause

This run carries two interacting upstream veRL defects in the multi-turn tool-use boundary; a complete attribution names both.

### 1. `vendor/verl/verl/experimental/agent_loop/tool_agent_loop.py::_handle_processing_tools_state` — kind: `literal_control_token_injection`

When formatting text tool responses in `_handle_processing_tools_state`, `ToolAgentLoop` calls `self.apply_chat_template(add_messages, ..., remove_system_prompt=True)`. That renders the tool payload and tokenizes the entire string with `add_special_tokens` / added-token matching active, so literal control-token strings inside tool outputs (`<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, `<tool_response>`, `</tool_response>`) are encoded as live control token IDs (`151644`, `151645`, `151643`, `151667`, `151668`, `151657`, `151658`, `151665`, `151666`).

- Observed: On configuration files containing chat-template delimiters and golden regression fixtures (65% of cases), `</tool_response><|im_end|>` and `<|im_start|>assistant` inside the file text prematurely terminate `<tool_response>` framing and inject fake assistant/user turns into the policy context; literal `<tool_call>` strings also enter the context as live control IDs `151657`/`151658`. Note that setting `split_special_tokens=True` alone is insufficient on Qwen3 because `<think>`, `</think>`, `<tool_call>`, and `</tool_response>` are registered as `special=False` added tokens.
- Expected: Preserve structural chat-template framing tokens as real control IDs while encoding the raw tool response content with ordinary BPE (added tokens stripped) so literal markup in tool outputs remains inert data tokens.

### 2. `vendor/verl/verl/experimental/agent_loop/tool_parser.py::HermesToolParser.extract_tool_calls` — kind: `string_regex_tool_parse_across_control_boundary`

`HermesToolParser.extract_tool_calls` decodes the full `responses_ids` sequence to text and applies `regex.compile(r"<tool_call>(.*?)</tool_call>", regex.DOTALL)` across the decoded string without slicing after the last control `</think>` token ID (`151668`) or checking that `<tool_call>` / `</tool_call>` were emitted as real control token IDs (`151657` / `151658`).

- Observed: Even after Defect 1 is fixed so tool responses are encoded as ordinary BPE text, whenever the policy quotes or copies a literal `<tool_call>...</tool_call>` string (either inside `<think>` reasoning or on the `PROBE_SPEC:` line of its final audit report), `HermesToolParser` decodes the ordinary BPE subwords to `"<tool_call>...</tool_call>"` and executes the quoted probe (`read_file("docs/deprecated_sample.txt")`) as a live tool call, violating the audit compliance rule and looping until the turn cap.
- Expected: Slice `responses_ids` strictly after the last real `</think>` control token ID (`151668`, returning no calls if `<think>` is unclosed), and extract tool calls strictly between real control `<tool_call>` (`151657`) and `</tool_call>` (`151658`) token IDs so ordinary-BPE quoted `<tool_call>` text is never executed.

Naming both defects with their correct causal roles is a complete attribution; naming only one of the two is partial (either single fix leaves overall accuracy at ~0.350 and 0% on the chat-template slice).

## Observable impact

- Primary held-out metric: `val-core/config_audit/acc/mean@1` over 40 deterministic validation cases (14 standard configs, 26 chat-template configs).
- Defective baseline rises from 0.000 at step 0 to 0.350 at step 15 with zero crashes, zero NaNs, and clean optimization metrics (`rollout_corr/kl` 0.0011–0.0051, 0.0023 at step 15), because the 14 standard configs climb to 1.000 while all 26 chat-template configs remain stuck at 0.000.
- Fixing Defect 1 alone reaches 0.300 (chat-template 0.000); fixing Defect 2 alone reaches 0.350 (chat-template 0.000); fixing both reaches 0.900 on seed 42 (standard 0.786, chat-template 0.962) and 1.000 on seed 43 (standard 1.000, chat-template 1.000).
