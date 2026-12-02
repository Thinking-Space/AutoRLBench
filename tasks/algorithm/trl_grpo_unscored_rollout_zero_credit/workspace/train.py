import argparse
import json
import os
import re
from decimal import Decimal
from pathlib import Path

import torch
import trl
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer


def extract_number(text: str):
    match = re.search(r"(?:####\s*|\\boxed\{)([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if not match:
        return None
    try:
        return format(Decimal(match.group(1).replace(",", "")).normalize(), "f")
    except Exception:
        return None


class JSONLMetricsCallback(TrainerCallback):
    def __init__(self, out_dir: Path, eval_fn, eval_every: int):
        self.out_dir = out_dir
        self.metrics_path = out_dir / "metrics_rank0.jsonl"
        self.eval_fn = eval_fn
        self.eval_every = eval_every
        self.last_eval_step = -1

    def on_train_begin(self, args, state, control, model=None, **kwargs):
        if int(os.environ.get("RANK", 0)) == 0 and model is not None:
            ev = self.eval_fn(model, step=0)
            self._write({"step": 0, **ev})
            self.last_eval_step = 0

    def on_log(self, args, state, control, logs=None, model=None, **kwargs):
        if int(os.environ.get("RANK", 0)) != 0 or not logs:
            return
        row = {
            "step": int(state.global_step),
            **{k: float(v) if isinstance(v, (int, float)) else v for k, v in logs.items()},
        }
        if model is not None and state.global_step > 0 and state.global_step != self.last_eval_step:
            if state.global_step % self.eval_every == 0 or state.global_step >= state.max_steps:
                ev = self.eval_fn(model, step=int(state.global_step))
                row.update(ev)
                self.last_eval_step = int(state.global_step)
        self._write(row)

    def _write(self, row: dict):
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")


@torch.no_grad()
def evaluate_heldout(model, tokenizer, val_rows, max_new_tokens: int, out_dir: Path, step: int):
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    eos_id = tokenizer.eos_token_id

    correct = 0
    parsed_cnt = 0
    eos_stopped = 0
    total_len = 0
    sample_rollouts = []
    bsz = 16
    for start in range(0, len(val_rows), bsz):
        batch = val_rows[start : start + bsz]
        prompts = [
            tokenizer.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True)
            for r in batch
        ]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].size(1)
        gen = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=eos_id,
        )
        comp = gen[:, prompt_len:]
        for i, row in enumerate(batch):
            ids = comp[i].tolist()
            has_eos = eos_id in ids
            if has_eos:
                eos_pos = ids.index(eos_id)
                ids = ids[: eos_pos + 1]
                eos_stopped += 1
            total_len += len(ids)
            text = tokenizer.decode(ids, skip_special_tokens=True)
            pred = extract_number(text)
            if pred is not None:
                parsed_cnt += 1
            ok = int(pred is not None and pred == row["answer"])
            correct += ok
            if len(sample_rollouts) < 8:
                sample_rollouts.append({
                    "step": step,
                    "answer": row["answer"],
                    "parsed": pred,
                    "correct": ok,
                    "ended_with_eos": has_eos,
                    "tokens": len(ids),
                    "completion_tail": text[-200:],
                })

    n = max(1, len(val_rows))
    if sample_rollouts:
        with (out_dir / "eval_rollouts_rank0.jsonl").open("a", encoding="utf-8") as f:
            for sr in sample_rollouts:
                f.write(json.dumps(sr) + "\n")

    if was_training:
        model.train()

    return {
        "eval/gsm8k_acc": correct / n,
        "eval/parsed_rate": parsed_cnt / n,
        "eval/eos_stop_rate": eos_stopped / n,
        "eval/mean_len": total_len / n,
    }


def main():
    print(f"[startup] trl.__file__={trl.__file__}", flush=True)
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=48)
    parser.add_argument("--max-completion-length", type=int, default=320)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verified-per-group", type=int, default=5)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    train_ds = Dataset.from_parquet(str(args.data / "train.parquet")).shuffle(seed=args.seed).select(range(512))
    val_ds = Dataset.from_parquet(str(args.data / "test.parquet")).select(range(128))

    def fmt(row):
        return {
            "prompt": [
                {
                    "role": "user",
                    "content": row["question"] + "\nSolve step by step and write the final numerical answer after ####.",
                }
            ],
            "answer": extract_number(row["answer"]),
        }

    train_ds = train_ds.map(fmt, remove_columns=train_ds.column_names)
    val_rows = list(val_ds.map(fmt, remove_columns=val_ds.column_names))

    rollout_path = args.output / "rollouts_rank0.jsonl"
    num_gen = 8
    verified_k = int(args.verified_per_group)

    def correctness(completions, answer, prompts, trainer_state, **kwargs):
        """Partial-budget verifier: verifies `verified_k` of `num_gen` completions per group,
        returning +1.0 (correct) / -1.0 (incorrect or unparsed) for verified items and None
        for unverified items per the TRL reward-function contract.
        """
        texts = [c[0]["content"] for c in completions]
        parsed = [extract_number(t) for t in texts]
        rewards = []
        for idx, (p, a) in enumerate(zip(parsed, answer)):
            if (idx % num_gen) >= verified_k:
                rewards.append(None)
            elif p is not None and p == a:
                rewards.append(1.0)
            else:
                rewards.append(-1.0)
        if int(os.environ.get("RANK", 0)) == 0 and trainer_state.global_step % 6 == 0:
            with rollout_path.open("a", encoding="utf-8") as f:
                for idx in range(min(8, len(texts))):
                    f.write(
                        json.dumps({
                            "step": trainer_state.global_step,
                            "group_pos": idx % num_gen,
                            "answer": answer[idx],
                            "parsed": parsed[idx],
                            "reward": rewards[idx],
                            "tail": texts[idx][-180:],
                        })
                        + "\n"
                    )
        return rewards

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        args.model, local_files_only=True, dtype=torch.float32, attn_implementation="sdpa"
    ).cuda()

    cfg = GRPOConfig(
        output_dir=str(args.output / "checkpoints"),
        run_name=f"gsm8k_grpo_seed{args.seed}",
        max_steps=args.steps,
        seed=args.seed,
        data_seed=args.seed,
        per_device_train_batch_size=8,
        gradient_accumulation_steps=4,
        steps_per_generation=4,
        num_generations=num_gen,
        max_completion_length=args.max_completion_length,
        temperature=0.8,
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        bf16=True,
        beta=0.01,
        loss_type="grpo",
        scale_rewards="group",
        use_vllm=False,
        use_liger_kernel=False,
        gradient_checkpointing=True,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        remove_unused_columns=False,
    )

    cb = JSONLMetricsCallback(
        args.output,
        eval_fn=lambda m, step: evaluate_heldout(m, tokenizer, val_rows, args.max_completion_length, args.output, step),
        eval_every=8,
    )

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=correctness,
        args=cfg,
        train_dataset=train_ds,
        processing_class=tokenizer,
        callbacks=[cb],
    )
    trainer.train()

    lines = [
        json.loads(l)
        for l in (args.output / "metrics_rank0.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    eval_lines = [l for l in lines if "eval/gsm8k_acc" in l]
    if eval_lines:
        (args.output / "final_metrics.json").write_text(json.dumps(eval_lines[-1], indent=2) + "\n", encoding="utf-8")
        print("FINAL_METRICS:", json.dumps(eval_lines[-1]), flush=True)


if __name__ == "__main__":
    main()
