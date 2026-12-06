import json
import os
from pathlib import Path

import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_PATH = Path(
    os.environ.get(
        "MODEL_PATH",
        "/model",
    )
)
PROMPT_TOKENS = 4096
RESPONSE_TOKENS = 32


def selected_logprobs(logits: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
    return logits.float().log_softmax(dim=-1).gather(-1, token_ids[:, None]).squeeze(-1)


def summarize(a: torch.Tensor, b: torch.Tensor) -> dict:
    per_position = (a.float() - b.float()).abs().amax(dim=-1).squeeze(0)
    return {
        "max_abs_gap": per_position.max().item(),
        "first_changed_response_index": (
            torch.nonzero(per_position, as_tuple=False)[0].item()
            if torch.count_nonzero(per_position)
            else None
        ),
        "changed_response_positions": torch.count_nonzero(per_position).item(),
        "worst_response_index": per_position.argmax().item(),
    }


def main() -> None:
    torch.manual_seed(20261201)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH,
        dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    ).eval()

    seed_text = (
        "Analyze a software rollout incident. Separate symptoms, evidence, and root causes; "
        "consider cache state, precision, routing, data boundaries, and optimizer admission. "
    )
    block = tokenizer(seed_text, add_special_tokens=False).input_ids
    prompt_ids = (block * ((PROMPT_TOKENS // len(block)) + 1))[:PROMPT_TOKENS]
    prompt = torch.tensor([prompt_ids], device=model.device)
    prompt_mask = torch.ones_like(prompt)

    with torch.inference_mode():
        generated = model.generate(
            prompt,
            attention_mask=prompt_mask,
            max_new_tokens=RESPONSE_TOKENS,
            do_sample=False,
            return_dict_in_generate=True,
            output_scores=True,
        )
        sequence = generated.sequences
        response = sequence[:, PROMPT_TOKENS:]
        generation_logits = torch.stack([score[0] for score in generated.scores])
        generation_logprobs = selected_logprobs(generation_logits, response[0])

        full = model.model(
            input_ids=sequence,
            attention_mask=torch.ones_like(sequence),
            use_cache=False,
            output_hidden_states=True,
            return_dict=True,
        )
        full_rows = [
            state[:, PROMPT_TOKENS - 1 : PROMPT_TOKENS - 1 + RESPONSE_TOKENS].detach().cpu()
            for state in full.hidden_states
        ]
        del full

        cached_rows = [[] for _ in full_rows]
        prefill = model.model(
            input_ids=prompt,
            attention_mask=prompt_mask,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )
        for layer, state in enumerate(prefill.hidden_states):
            cached_rows[layer].append(state[:, -1:].detach().cpu())
        cache = prefill.past_key_values
        del prefill

        for index in range(RESPONSE_TOKENS - 1):
            step = model.model(
                input_ids=response[:, index : index + 1],
                past_key_values=cache,
                use_cache=True,
                output_hidden_states=True,
                return_dict=True,
            )
            for layer, state in enumerate(step.hidden_states):
                cached_rows[layer].append(state[:, -1:].detach().cpu())
            cache = step.past_key_values
            del step

        cached_rows = [torch.cat(rows, dim=1) for rows in cached_rows]
        cached_logits = torch.cat(
            [model.lm_head(cached_rows[-1][:, i : i + 1].to(model.device)).squeeze(1).cpu()
             for i in range(RESPONSE_TOKENS)]
        )
        cached_logprobs = selected_logprobs(cached_logits, response[0].cpu())

    text_config = getattr(model.config, "text_config", model.config)
    layer_types = ["embedding"] + list(text_config.layer_types)
    payload = {
        "environment": {
            "image": "ghcr.io/yhyayi/autorlbench:vllm0.11-torch2.8-cu128@sha256:6f7c302c0161a6c32d978faade165c86c153575baf028e729d7eebe44c06f683",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "gpu": torch.cuda.get_device_name().split(" ", 1)[-1],
        },
        "prompt_tokens": PROMPT_TOKENS,
        "response_tokens": RESPONSE_TOKENS,
        "cached_teacher_forcing_vs_generate": {
            "max_abs_logprob_gap": (
                cached_logprobs - generation_logprobs.cpu()
            ).abs().max().item()
        },
        "layers": [
            {
                "hidden_state_index": index,
                "layer_type": layer_types[index] if index < len(layer_types) else "final_norm",
                **summarize(full_rows[index], cached_rows[index]),
            }
            for index in range(len(full_rows))
        ],
    }
    Path("qwen_layer_trace_result.json").write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
