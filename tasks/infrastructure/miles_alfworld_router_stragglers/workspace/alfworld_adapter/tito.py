"""Qwen3 TITO context extension and exact-prefix episode packing."""
from copy import deepcopy
from collections.abc import Mapping
from numbers import Integral

from alfworld_adapter.protocol import render_prompt


def token_id_list(value):
    """Normalize both older list and newer BatchEncoding tokenizer outputs."""
    if isinstance(value, Mapping):
        value = value["input_ids"]
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], (list, tuple)):
        value = value[0]
    if not isinstance(value, (list, tuple)) or any(not isinstance(i, Integral) or isinstance(i, bool) for i in value):
        raise TypeError(f"Expected a flat sequence of integer token IDs, got {type(value).__name__}")
    return [int(i) for i in value]


def initial_ids(tokenizer, obs, commands, task, history):
    messages = [{"role": "user", "content": render_prompt(obs, commands, task, history)}]
    return token_id_list(tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, enable_thinking=False))


def next_ids(tokenizer, previous_tokens, obs, commands, task, turn):
    actions = "\n".join(repr(c) for c in commands if c != "help")
    content = (
        f"Task: {task}\nStep {turn}. Environment observation: {obs}\n"
        f"Admissible actions: [{actions}]\n"
        "Reason inside <think> </think> and choose one action inside <action> </action>."
    )
    # Like Agentic RL Lab: append only the unsampled assistant boundary and
    # new observation. Never decode and re-tokenize an assistant completion.
    closing = tokenizer.encode("<|im_end|>\n", add_special_tokens=False)
    prefix = tokenizer.encode("<|im_start|>user\n", add_special_tokens=False)
    suffix = token_id_list(tokenizer.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False))
    if suffix[:len(prefix)] != prefix or not closing:
        raise ValueError("ALFWorld TITO requires the Qwen3 user/assistant chat template")
    overlap = next((n for n in range(min(len(closing), len(previous_tokens)), 0, -1)
                    if previous_tokens[-n:] == closing[:n]), 0)
    return list(previous_tokens) + list(closing[overlap:]) + suffix


class EpisodePacker:
    """Append exact prefix extensions into one episode training row.

    Mirrors the prefix check in Miles AppWorld's EpisodePacker. The
    response tail includes environment tokens with zero mask/logprob.
    """
    def __init__(self):
        self.samples = []
        self.masked_context_tokens = 0

    def add(self, turn, number):
        turn.validate()
        n = turn.response_length
        if n <= 0 or sum(turn.loss_mask) != n:
            raise ValueError("Expected a nonempty sampled completion")
        prefix = turn.tokens[:-n]
        current = self.samples[-1] if self.samples else None
        if current is None:
            row = deepcopy(turn)
            row.metadata = dict(row.metadata or {})
            row.metadata["ppo_turns"] = [{"turn_number": number, "response_offset": 0,
                                          "action_length": n}]
            self.samples.append(row)
            return
        if prefix[:len(current.tokens)] != current.tokens:
            raise ValueError("Non-prefix TITO transition: rollout/learner context mismatch")
        gap = prefix[len(current.tokens):]
        offset = current.response_length + len(gap)
        current.tokens.extend(gap + turn.tokens[-n:])
        current.loss_mask.extend([0]*len(gap) + turn.loss_mask)
        current.rollout_log_probs.extend([0.0]*len(gap) + turn.rollout_log_probs)
        current.response_length += len(gap) + n
        current.metadata["ppo_turns"].append(
            {"turn_number": number, "response_offset": offset, "action_length": n})
        self.masked_context_tokens += len(gap)
        current.validate()

    def finish(self, tokenizer):
        if len(self.samples) != 1:
            raise ValueError("Expected one nonempty TITO trajectory")
        for row in self.samples:
            row.response = tokenizer.decode(row.tokens[-row.response_length:],
                                            skip_special_tokens=False)
            row.validate()
        return self.samples
