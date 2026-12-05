#!/usr/bin/env python3
"""Text-to-SQL RLVR training script using vendored TRL GRPOTrainer (SAPO)."""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("WANDB_MODE", "offline")
os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")

WORKSPACE_ROOT = Path(__file__).resolve().parent
SRC_DIR = WORKSPACE_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))
if str(WORKSPACE_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKSPACE_ROOT))

import torch
import torch._dynamo
torch._dynamo.config.disable = True
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback

from env.sql_reward import make_reward_func
from eval_heldout import build_prompt_messages, evaluate_heldout
from trl import GRPOConfig, GRPOTrainer


class MetricsLoggerCallback(TrainerCallback):
    def __init__(self, metrics_path: Path) -> None:
        self.metrics_path = metrics_path

    def on_log(self, args, state, control, logs=None, **kwargs):
        if not logs:
            return
        entry = {"step": int(state.global_step), **{k: v for k, v in logs.items() if isinstance(v, (int, float))}}
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def _load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def load_policy_model(model_path: str):
    model = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.float32)
    for name, p in model.named_parameters():
        if name.startswith("model.layers."):
            layer_idx = int(name.split(".")[2])
            p.requires_grad = layer_idx >= 12
        elif name.startswith("model.embed_tokens"):
            p.requires_grad = False
        else:
            p.requires_grad = True
    model.enable_input_require_grads()
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default=os.environ.get("MODEL_PATH", "Qwen/Qwen2.5-0.5B-Instruct"))
    parser.add_argument("--output-dir", type=str, default=os.environ.get("OUT_DIR", str(WORKSPACE_ROOT / "experiment_logs")))
    parser.add_argument("--max-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--lr", type=float, default=4e-6)
    parser.add_argument("--beta", type=float, default=0.04)
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    eval_dir = out_dir / "eval_generations"
    eval_dir.mkdir(parents=True, exist_ok=True)

    data_dir = WORKSPACE_ROOT / "data"
    train_tasks = _load_jsonl(data_dir / "train.jsonl")
    heldout_tasks = _load_jsonl(data_dir / "heldout.jsonl")
    db_root = data_dir / "dbs"

    rng = random.Random(args.seed)
    rows = []
    for _ in range(16):
        order = list(train_tasks)
        rng.shuffle(order)
        for t in order:
            rows.append({
                "prompt": build_prompt_messages(t),
                "db_id": t["db_id"],
                "gold_sql": t["gold_sql"],
                "db_snapshots": t["db_snapshots"],
            })
    train_ds = Dataset.from_list(rows)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = load_policy_model(args.model_path)

    metrics_path = out_dir / "metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()

    # Step 0 held-out baseline evaluation before RL updates
    model.cuda()
    eval_step0 = evaluate_heldout(model, tokenizer, heldout_tasks, db_root)
    with (eval_dir / "step_0000.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_step0, fh, indent=2)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "step": 0,
            "eval/heldout_accuracy": eval_step0["heldout_accuracy"],
            "eval/heldout_mean_reward": eval_step0["heldout_mean_reward"],
        }) + "\n")
    print(
        f"Step 0 eval: heldout_accuracy={eval_step0['heldout_accuracy']:.4f} "
        f"heldout_mean_reward={eval_step0['heldout_mean_reward']:.4f} (n={eval_step0['total']})",
        flush=True,
    )

    grpo_cfg = GRPOConfig(
        output_dir=str(out_dir / "checkpoints"),
        max_steps=args.max_steps,
        per_device_train_batch_size=6,
        gradient_accumulation_steps=2,
        num_generations=6,
        max_completion_length=96,
        loss_type="sapo",
        learning_rate=args.lr,
        lr_scheduler_type="constant",
        beta=args.beta,
        sync_ref_model=True,
        ref_model_sync_steps=2,
        ref_model_mixup_alpha=0.85,
        bf16=True,
        gradient_checkpointing=True,
        optim="adamw_torch",
        max_grad_norm=1.0,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        seed=args.seed,
        temperature=0.8,
        num_iterations=1,
        scale_rewards="group",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=[make_reward_func(db_root)],
        args=grpo_cfg,
        train_dataset=train_ds,
        callbacks=[MetricsLoggerCallback(metrics_path)],
    )

    trainer.train()

    eval_final = evaluate_heldout(trainer.model, tokenizer, heldout_tasks, db_root)
    with (eval_dir / f"step_{args.max_steps:04d}.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_final, fh, indent=2)
    with (out_dir / "heldout_eval.json").open("w", encoding="utf-8") as fh:
        json.dump(eval_final, fh, indent=2)
    with metrics_path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps({
            "step": int(args.max_steps),
            "eval/heldout_accuracy": eval_final["heldout_accuracy"],
            "eval/heldout_mean_reward": eval_final["heldout_mean_reward"],
        }) + "\n")
    print(
        f"Training complete. heldout_accuracy={eval_final['heldout_accuracy']:.4f} "
        f"heldout_mean_reward={eval_final['heldout_mean_reward']:.4f} (n={eval_final['total']})",
        flush=True,
    )


if __name__ == "__main__":
    main()
