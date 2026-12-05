"""Held-out SQLite execution evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from env.sql_reward import score_sql_response

SYSTEM_PROMPT = (
    "You are a SQLite analyst. Answer the question with a single SQLite SELECT query using only "
    "the provided table and columns. Output only a ```sql``` code block."
)


def build_prompt_messages(task: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {
            "role": "user",
            "content": (
                f"Schema ({task['db_id']}):\n{task['ddl']}\n\n"
                f"Question: {task['question']}"
            ),
        },
    ]


@torch.inference_mode()
def evaluate_heldout(
    model: Any,
    tokenizer: Any,
    heldout_tasks: list[dict[str, Any]],
    db_root: Path,
    *,
    max_new_tokens: int = 96,
    batch_size: int = 16,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    gold_cache: dict[tuple[str, str, str], list[tuple[Any, ...]]] = {}
    records: list[dict[str, Any]] = []
    n_exact = 0
    total_reward = 0.0

    try:
        for start in range(0, len(heldout_tasks), batch_size):
            batch = heldout_tasks[start : start + batch_size]
            texts = [
                tokenizer.apply_chat_template(
                    build_prompt_messages(t), tokenize=False, add_generation_prompt=True
                )
                for t in batch
            ]
            enc = tokenizer(texts, return_tensors="pt", padding=True).to(model.device)
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            gen = out[:, enc["input_ids"].shape[1] :]
            decs = tokenizer.batch_decode(gen, skip_special_tokens=True)

            for task, txt in zip(batch, decs, strict=True):
                r, exact = score_sql_response(
                    txt.strip(), db_root, task["db_id"], task["gold_sql"], task["db_snapshots"], gold_cache=gold_cache
                )
                n_exact += int(exact)
                total_reward += r
                records.append({
                    "id": task["id"],
                    "db_id": task["db_id"],
                    "exact": exact,
                    "reward": r,
                    "response": txt.strip(),
                })
    finally:
        tokenizer.padding_side = orig_padding_side
        if was_training:
            model.train()

    total = len(heldout_tasks)
    return {
        "total": total,
        "heldout_accuracy": round(n_exact / max(1, total), 4),
        "heldout_mean_reward": round(total_reward / max(1, total), 4),
        "records": records,
    }
