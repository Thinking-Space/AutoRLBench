"""Single-GPU multi-turn GRPO trainer on ALFWorld with Qwen3-4B."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import glob
import json
import math
import os
from pathlib import Path
import random
import re
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import alfworld.agents.environment as alf_env


ACTION_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.DOTALL | re.IGNORECASE)

SYSTEM_PROMPT = (
    "You are an intelligent embodied agent in a household text environment.\n"
    "At each step, first explain your reasoning inside <plan>...</plan> (2-4 sentences checking the goal, current state, visited receptacles, and next subgoal), then choose ONE available command inside <action>...</action>.\n"
    "Reply in the exact format:\n"
    "<plan>your step-by-step reasoning</plan>\n<action>one available command</action>"
)


@dataclass
class TurnRecord:
    prompt_text: str
    response_text: str
    response_token_ids: List[int]
    old_logprobs: List[float]
    advantage: float
    group_id: str
    traj_id: str
    turn_idx: int
    invalid: bool
    truncated: bool
    episode_success: bool


def parse_alfworld_action(text: str) -> Tuple[Optional[str], bool]:
    m = ACTION_RE.search(text or "")
    if not m:
        return None, False
    act = " ".join(m.group(1).strip().split())
    return (act if act else None), bool(act)


def compute_group_advantages_zero_mean(rewards: Sequence[float]) -> List[float]:
    if not rewards:
        return []
    mean_r = sum(rewards) / len(rewards)
    diffs = [r - mean_r for r in rewards]
    var = sum(d * d for d in diffs) / len(diffs)
    if var < 1e-12:
        return [0.0 for _ in rewards]
    std = math.sqrt(var)
    return [d / std for d in diffs]


def compute_token_mass_stats(records: Sequence[TurnRecord], valid_only: bool = False) -> Dict[str, float]:
    m_pos = 0.0
    m_neg = 0.0
    pos_toks = 0
    neg_toks = 0
    for rec in records:
        if valid_only and rec.invalid:
            continue
        n = len(rec.response_token_ids)
        if n <= 0:
            continue
        if rec.advantage > 0.0:
            m_pos += n * rec.advantage
            pos_toks += n
        elif rec.advantage < 0.0:
            m_neg += n * (-rec.advantage)
            neg_toks += n
    ratio = (m_neg / m_pos) if m_pos > 1e-12 else (float("inf") if m_neg > 0.0 else 1.0)
    return {
        "m_pos": m_pos,
        "m_neg": m_neg,
        "m_neg_over_m_pos": ratio,
        "pos_tokens": float(pos_toks),
        "neg_tokens": float(neg_toks),
    }


def apply_truncation_mask(records: List[TurnRecord]) -> Tuple[List[TurnRecord], Dict[str, int]]:
    """Zero only positive advantages on length-truncated invalid turns; keep negative length brake."""
    bad_total = 0
    bad_pos = 0
    bad_neg = 0
    masked_count = 0
    out: List[TurnRecord] = []
    for r in records:
        bad = bool(r.truncated and r.invalid)
        if bad:
            bad_total += 1
            if r.advantage > 0.0:
                bad_pos += 1
            elif r.advantage < 0.0:
                bad_neg += 1
        new_adv = r.advantage
        if bad and r.advantage > 0.0:
            new_adv = 0.0
            masked_count += 1
        out.append(TurnRecord(**{**r.__dict__, "advantage": new_adv}))
    return out, {
        "bad_total": bad_total,
        "bad_pos": bad_pos,
        "bad_neg": bad_neg,
        "masked_count": masked_count,
    }


def rebalance_token_mass(records: List[TurnRecord]) -> Tuple[List[TurnRecord], Dict[str, float]]:
    before = compute_token_mass_stats(records)
    m_pos, m_neg = before["m_pos"], before["m_neg"]
    if m_pos <= 1e-12 or m_neg <= 1e-12:
        return records, {"scale_pos": 1.0, "scale_neg": 1.0, **before}
    target = 0.5 * (m_pos + m_neg)
    s_pos = target / m_pos
    s_neg = target / m_neg
    out = [
        TurnRecord(
            **{
                **r.__dict__,
                "advantage": (
                    r.advantage * s_pos
                    if r.advantage > 0.0
                    else (r.advantage * s_neg if r.advantage < 0.0 else 0.0)
                ),
            }
        )
        for r in records
    ]
    after = compute_token_mass_stats(out)
    return out, {
        "scale_pos": s_pos,
        "scale_neg": s_neg,
        "ratio_before": before["m_neg_over_m_pos"],
        "ratio_after": after["m_neg_over_m_pos"],
    }


class SingleAlfworldGame:
    """Thin wrapper around a single public AlfredTWEnv game file with history_length window."""

    def __init__(self, game_file: str, max_steps: int = 25, history_length: int = 2):
        self.game_file = game_file
        self.max_steps = max_steps
        self.history_length = history_length
        self.turn = 0
        self.done = False
        self.success = False
        self.init_obs = ""
        self.recent_steps: List[Tuple[str, str]] = []
        self.admissible: List[str] = []

        cfg = {
            "dataset": {
                "data_path": os.path.dirname(game_file),
                "eval_id_data_path": os.path.dirname(game_file),
                "eval_ood_data_path": os.path.dirname(game_file),
                "num_train_games": 1,
                "num_eval_games": 1,
            },
            "logic": {
                "domain": os.path.join(os.environ["ALFWORLD_DATA"], "logic/alfred.pddl"),
                "grammar": os.path.join(os.environ["ALFWORLD_DATA"], "logic/alfred.twl2"),
            },
            "env": {
                "type": "AlfredTWEnv",
                "domain_randomization": False,
                "task_types": [1, 2, 3, 4, 5, 6],
                "expert_timeout_steps": 150,
                "expert_type": "handcoded",
                "goal_desc_human_anns_prob": 0.0,
            },
            "general": {
                "random_seed": 42,
                "use_cuda": False,
                "visdom": False,
                "task": "alfred",
                "training_method": "dagger",
                "save_path": ".",
                "observation_pool_capacity": 3,
                "hide_init_receptacles": False,
                "training": {
                    "batch_size": 1,
                    "max_episode": 1,
                    "smoothing_eps": 0.1,
                    "optimizer": {"learning_rate": 0.001, "clip_grad_norm": 5},
                },
                "evaluate": {
                    "run_eval": False,
                    "batch_size": 1,
                    "env": {"type": "AlfredTWEnv"},
                    "controllers": {"oracle": False, "random": False},
                },
                "checkpoint": {
                    "report_frequency": 1000,
                    "experiment_tag": "test",
                    "load_pretrained": False,
                    "load_from_tag": "not loading anything",
                },
                "model": {
                    "encoder_layers": 1,
                    "decoder_layers": 1,
                    "encoder_conv_num": 5,
                    "block_hidden_dim": 64,
                    "nhead": 1,
                    "dropout": 0.1,
                    "recurrent": True,
                },
            },
            "rl": {
                "action_space": "admissible",
                "max_target_length": 20,
                "beam_width": 10,
                "generate_top_k": 3,
                "training": {
                    "max_nb_steps_per_episode": max_steps,
                    "learn_start_from_this_episode": 0,
                    "target_net_update_frequency": 500,
                },
                "replay": {
                    "accumulate_reward_from_final": False,
                    "count_reward_lambda": 0.0,
                    "novel_object_reward_lambda": 0.0,
                    "discount_gamma_game_reward": 0.9,
                    "discount_gamma_count_reward": 0.5,
                    "discount_gamma_novel_object_reward": 0.5,
                    "replay_memory_capacity": 500000,
                    "replay_memory_priority_fraction": 0.5,
                    "update_per_k_game_steps": 5,
                    "replay_batch_size": 64,
                    "multi_step": 3,
                    "replay_sample_history_length": 4,
                    "replay_sample_update_from": 2,
                },
                "epsilon_greedy": {
                    "noisy_net": False,
                    "epsilon_anneal_episodes": 1000,
                    "epsilon_anneal_from": 0.3,
                    "epsilon_anneal_to": 0.1,
                },
            },
            "dagger": {
                "action_space": "generation",
                "max_target_length": 20,
                "beam_width": 10,
                "generate_top_k": 5,
                "unstick_by_beam_search": False,
                "training": {"max_nb_steps_per_episode": max_steps},
                "fraction_assist": {
                    "fraction_assist_anneal_episodes": 50000,
                    "fraction_assist_anneal_from": 1.0,
                    "fraction_assist_anneal_to": 0.01,
                },
                "fraction_random": {
                    "fraction_random_anneal_episodes": 0,
                    "fraction_random_anneal_from": 0.0,
                    "fraction_random_anneal_to": 0.0,
                },
                "replay": {
                    "replay_memory_capacity": 500000,
                    "update_per_k_game_steps": 5,
                    "replay_batch_size": 64,
                    "replay_sample_history_length": 4,
                    "replay_sample_update_from": 2,
                },
            },
            "vision_dagger": {
                "model_type": "resnet",
                "resnet_fc_dim": 64,
                "maskrcnn_top_k_boxes": 10,
                "use_exploration_frame_feats": False,
                "sequence_aggregation_method": "sum",
            },
        }
        tw = alf_env.get_environment("AlfredTWEnv")(cfg, train_eval="eval_in_distribution")
        tw.game_files = [game_file]
        tw.num_games = 1
        self._env = tw.init_env(batch_size=1)

    def reset(self) -> str:
        obs, infos = self._env.reset()
        self.init_obs = obs[0]
        self.admissible = [c for c in infos["admissible_commands"][0] if c != "help"]
        self.turn = 0
        self.done = False
        self.success = False
        self.recent_steps = []
        return self.render_user_prompt()

    def render_user_prompt(self) -> str:
        lines = [self.init_obs]
        if self.recent_steps:
            lines.append("\nPrevious action/observation pairs:")
            for act, ob in self.recent_steps[-self.history_length:]:
                lines.append(f"> {act}\n{ob}")
        lines.append("\nAvailable commands: " + ", ".join(self.admissible[:30]))
        lines.append(f"Steps remaining: {max(0, self.max_steps - self.turn)}")
        return "\n".join(lines)

    def step(self, raw_response: str) -> Tuple[str, float, bool, Dict[str, Any]]:
        self.turn += 1
        action, valid_fmt = parse_alfworld_action(raw_response)
        valid_cmd = bool(valid_fmt and action in self.admissible)
        if valid_cmd and action is not None:
            obs, scores, dones, infos = self._env.step([action])
            ob_text = obs[0]
            self.admissible = [c for c in infos["admissible_commands"][0] if c != "help"]
            self.success = bool(infos.get("won", [False])[0]) or float(scores[0]) > 0.0
            self.done = bool(dones[0]) or self.success
            self.recent_steps.append((action, ob_text))
        else:
            ob_text = "Nothing happens. Choose one available command inside <action>...</action>."
            self.recent_steps.append((action or "<invalid>", ob_text))
        if not self.done and self.turn >= self.max_steps:
            self.done = True
        return self.render_user_prompt(), (1.0 if self.success else 0.0), self.done, {
            "turn": self.turn,
            "action": action,
            "invalid": not valid_cmd,
            "success": self.success,
        }


def collect_balanced_games(data_root: str, split: str, prefixes: Sequence[str], limit: int, seed: int) -> List[str]:
    buckets: List[List[str]] = []
    for pref in prefixes:
        pattern = os.path.join(data_root, "json_2.1.1", split, f"{pref}*", "*", "game.tw-pddl")
        files = sorted(glob.glob(pattern))
        rng = random.Random(f"{split}:{pref}:{seed}")
        rng.shuffle(files)
        buckets.append(files)
    out: List[str] = []
    idx = 0
    while len(out) < limit:
        added = False
        for b in buckets:
            if idx < len(b) and len(out) < limit:
                out.append(b[idx])
                added = True
        if not added:
            break
        idx += 1
    return out


def run_experiment(args: argparse.Namespace) -> None:
    import torch
    import torch.nn.functional as F
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    prefixes = [p.strip() for p in args.task_prefixes.split(",") if p.strip()]

    train_games = collect_balanced_games(os.environ["ALFWORLD_DATA"], "train", prefixes, limit=240, seed=args.seed)
    eval_games = collect_balanced_games(os.environ["ALFWORLD_DATA"], "valid_unseen", prefixes, limit=args.eval_tasks, seed=args.seed + 99)
    print(
        f"[init] model={args.model} bal={args.balance_mode} "
        f"train={len(train_games)} eval_unseen={len(eval_games)} prefixes={prefixes}",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    base_model = AutoModelForCausalLM.from_pretrained(
        args.model, dtype=dtype, attn_implementation="sdpa", trust_remote_code=True
    ).to(device)
    base_model.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        lora_dropout=0.0,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.0)
    tag_token_ids = tokenizer.encode("<action>", add_special_tokens=False)

    def format_prompt(user_text: str) -> str:
        msgs = [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": user_text}]
        try:
            txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=True, enable_thinking=bool(args.enable_thinking)
            )
        except TypeError:
            txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        if args.strip_empty_think and not args.enable_thinking:
            for suf in ("<think>\n\n</think>\n\n", "<think>\n</think>\n"):
                if txt.endswith(suf):
                    txt = txt[: -len(suf)]
                    break
        return txt

    @torch.no_grad()
    def batch_generate(prompts: List[str], temperature: float, max_new_tokens: int) -> List[Tuple[str, List[int], bool]]:
        model.eval()
        model.config.use_cache = True
        enc = tokenizer(prompts, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(device)
        prompt_len = enc["input_ids"].shape[1]
        gen_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "pad_token_id": tokenizer.pad_token_id,
            "eos_token_id": tokenizer.eos_token_id,
        }
        if temperature > 0.0:
            gen_kwargs.update({"do_sample": True, "temperature": temperature, "top_p": args.top_p})
        else:
            gen_kwargs.update({"do_sample": False})
        out_ids = model.generate(**enc, **gen_kwargs)
        results: List[Tuple[str, List[int], bool]] = []
        for i in range(len(prompts)):
            resp_ids = out_ids[i, prompt_len:].tolist()
            while resp_ids and resp_ids[-1] == tokenizer.pad_token_id:
                resp_ids.pop()
            truncated = len(resp_ids) >= max_new_tokens and (not resp_ids or resp_ids[-1] != tokenizer.eos_token_id)
            text = tokenizer.decode(resp_ids, skip_special_tokens=True)
            results.append((text, resp_ids, truncated))
        return results

    @torch.no_grad()
    def score_logprobs(prompt_text: str, resp_ids: List[int]) -> List[float]:
        if not resp_ids:
            return []
        model.eval()
        model.config.use_cache = False
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        full_ids = torch.tensor([p_ids + resp_ids], dtype=torch.long, device=device)
        logits = model(input_ids=full_ids).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(resp_ids)]
        logp = F.log_softmax(logits.float(), dim=-1)
        tgt = torch.tensor(resp_ids, dtype=torch.long, device=device)
        return logp.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).cpu().tolist()

    @torch.no_grad()
    def measure_syntax_logprob(sample_prompts: List[str]) -> float:
        vals = []
        for p in sample_prompts[:12]:
            prefix = p + "<plan>I should inspect the likely receptacle.</plan>\n"
            lps = score_logprobs(prefix, tag_token_ids)
            if lps:
                vals.append(sum(lps) / len(lps))
        return sum(vals) / len(vals) if vals else 0.0

    def rollout_games(
        game_list: List[str], repeats: int, temperature: float, compute_old_lp: bool = True
    ) -> Tuple[List[Dict[str, Any]], List[TurnRecord], List[Dict[str, Any]]]:
        envs = []
        for idx, gf in enumerate(game_list):
            gid = f"g{idx:03d}"
            for r in range(repeats):
                env = SingleAlfworldGame(gf, max_steps=args.max_steps, history_length=args.history_length)
                obs = env.reset()
                envs.append((gid, f"{gid}_r{r}", env, obs))

        raw_turns: Dict[str, List[Dict[str, Any]]] = {tid: [] for _, tid, _, _ in envs}
        active = list(envs)
        while active:
            prompts = [format_prompt(obs) for _, _, _, obs in active]
            gens = batch_generate(prompts, temperature=temperature, max_new_tokens=args.max_new_tokens)
            next_active = []
            for (gid, tid, env, _), p_txt, (r_txt, r_ids, trunc) in zip(active, prompts, gens):
                next_obs, _, done, info = env.step(r_txt)
                raw_turns[tid].append({
                    "prompt_text": p_txt,
                    "response_text": r_txt,
                    "response_token_ids": r_ids,
                    "truncated": trunc,
                    "turn_idx": info["turn"],
                    "invalid": info["invalid"],
                })
                if not done:
                    next_active.append((gid, tid, env, next_obs))
            active = next_active

        by_group: Dict[str, List[Tuple[str, SingleAlfworldGame]]] = {}
        for gid, tid, env, _ in envs:
            by_group.setdefault(gid, []).append((tid, env))

        episodes: List[Dict[str, Any]] = []
        records: List[TurnRecord] = []
        sample_turns: List[Dict[str, Any]] = []
        for gid, items in by_group.items():
            rewards = [1.0 if env.success else 0.0 for _, env in items]
            advs = compute_group_advantages_zero_mean(rewards)
            for (tid, env), adv in zip(items, advs):
                turns = raw_turns[tid]
                n_trunc = sum(1 for x in turns if x["truncated"])
                n_inv = sum(1 for x in turns if x["invalid"])
                n_bad = sum(1 for x in turns if x["truncated"] and x["invalid"])
                episodes.append({
                    "group_id": gid,
                    "traj_id": tid,
                    "success": env.success,
                    "turns": len(turns),
                    "invalid_turns": n_inv,
                    "truncated_turns": n_trunc,
                    "bad_turns": n_bad,
                    "total_tokens": sum(len(x["response_token_ids"]) for x in turns),
                    "advantage": adv,
                })
                if len(sample_turns) < 12 and turns:
                    x0 = turns[-1]
                    sample_turns.append({
                        "traj_id": tid,
                        "success": env.success,
                        "advantage": round(adv, 4),
                        "turn_idx": x0["turn_idx"],
                        "truncated": x0["truncated"],
                        "invalid": x0["invalid"],
                        "tokens": len(x0["response_token_ids"]),
                        "tail": x0["response_text"][-220:],
                    })
                if abs(adv) > 1e-12:
                    for x in turns:
                        old_lp = score_logprobs(x["prompt_text"], x["response_token_ids"]) if compute_old_lp else []
                        records.append(TurnRecord(
                            prompt_text=x["prompt_text"],
                            response_text=x["response_text"],
                            response_token_ids=x["response_token_ids"],
                            old_logprobs=old_lp,
                            advantage=adv,
                            group_id=gid,
                            traj_id=tid,
                            turn_idx=x["turn_idx"],
                            invalid=x["invalid"],
                            truncated=x["truncated"],
                            episode_success=env.success,
                        ))
        return episodes, records, sample_turns

    def summarize_eps(eps: List[Dict[str, Any]]) -> Dict[str, float]:
        n = max(1, len(eps))
        tot_t = max(1, sum(e["turns"] for e in eps))
        wins = [e for e in eps if e["success"]]
        loses = [e for e in eps if not e["success"]]
        return {
            "sr": len(wins) / n,
            "inv_rate": sum(e["invalid_turns"] for e in eps) / tot_t,
            "trunc_rate": sum(e["truncated_turns"] for e in eps) / tot_t,
            "bad_rate": sum(e["bad_turns"] for e in eps) / tot_t,
            "avg_turns": tot_t / n,
            "win_avg_tokens": sum(e["total_tokens"] for e in wins) / max(1, len(wins)),
            "lose_avg_tokens": sum(e["total_tokens"] for e in loses) / max(1, len(loses)),
        }

    def eval_heldout(step_tag: int = 0) -> Dict[str, Any]:
        # Primary: seeded T=0.4 (paired across arms)
        torch.manual_seed(args.seed + 777)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(args.seed + 777)
        eps04, _, _ = rollout_games(eval_games, repeats=1, temperature=args.eval_temp, compute_old_lp=False)
        st04 = summarize_eps(eps04)
        wins04 = [1 if e["success"] else 0 for e in eps04]

        # Secondary: greedy T=0.0
        eps00, _, _ = rollout_games(eval_games, repeats=1, temperature=0.0, compute_old_lp=False)
        st00 = summarize_eps(eps00)
        wins00 = [1 if e["success"] else 0 for e in eps00]

        sample_p = [format_prompt(SingleAlfworldGame(gf, max_steps=args.max_steps).reset()) for gf in eval_games[:12]]
        res = {
            "heldout_sr": st04["sr"],
            "heldout_inv_rate": st04["inv_rate"],
            "heldout_trunc_rate": st04["trunc_rate"],
            "heldout_bad_rate": st04["bad_rate"],
            "heldout_avg_turns": st04["avg_turns"],
            "heldout_sr_t00": st00["sr"],
            "heldout_trunc_t00": st00["trunc_rate"],
            "heldout_inv_t00": st00["inv_rate"],
            "syntax_tag_logprob": measure_syntax_logprob(sample_p),
        }
        (out_dir / f"eval_step{step_tag:02d}.json").write_text(
            json.dumps({**res, "wins_t04": wins04, "wins_t00": wins00, "eval_games": eval_games}, indent=2) + "\n",
            encoding="utf-8",
        )
        return res

    metrics_path = out_dir / "metrics.jsonl"
    rollouts_path = out_dir / "sample_rollouts.jsonl"

    t0 = time.time()
    init_ev = {} if args.skip_init_eval else eval_heldout(step_tag=0)
    row0: Dict[str, Any] = {"step": 0, "balance_mode": args.balance_mode, "elapsed_s": round(time.time() - t0, 1), **init_ev}
    if args.screen_games > 0:
        sc_eps, sc_recs, sc_samples = rollout_games(train_games[: args.screen_games], repeats=args.group_size, temperature=args.rollout_temp, compute_old_lp=False)
        sc_st = summarize_eps(sc_eps)
        sc_tm_all = compute_token_mass_stats(sc_recs, valid_only=False)
        sc_tm_val = compute_token_mass_stats(sc_recs, valid_only=True)
        _, sc_mstats = apply_truncation_mask(sc_recs)
        row0.update({
            "screen_sr": sc_st["sr"],
            "screen_trunc_rate": sc_st["trunc_rate"],
            "screen_inv_rate": sc_st["inv_rate"],
            "screen_bad_rate": sc_st["bad_rate"],
            "screen_bad_pos": sc_mstats["bad_pos"],
            "screen_bad_neg": sc_mstats["bad_neg"],
            "screen_m_neg_over_m_pos": sc_tm_all["m_neg_over_m_pos"],
            "screen_valid_m_neg_over_m_pos": sc_tm_val["m_neg_over_m_pos"],
            "screen_elapsed_s": round(time.time() - t0, 1),
        })
        with rollouts_path.open("a", encoding="utf-8") as rf:
            for s in sc_samples:
                rf.write(json.dumps({"step": 0, **s}) + "\n")
    print(f"[step 00] {json.dumps(row0)}", flush=True)
    with metrics_path.open("a", encoding="utf-8") as mf:
        mf.write(json.dumps(row0) + "\n")

    game_cursor = 0
    for step in range(1, args.updates + 1):
        ts = time.time()
        resamples = 0
        while True:
            batch_games = [train_games[(game_cursor + j) % len(train_games)] for j in range(args.prompts_per_step)]
            game_cursor = (game_cursor + args.prompts_per_step) % len(train_games)
            eps, records, samples = rollout_games(batch_games, repeats=args.group_size, temperature=args.rollout_temp, compute_old_lp=True)
            if records or (not args.dynamic_sampling) or resamples >= 3:
                break
            resamples += 1

        # Keep token denominator identical across unmasked / mask_a / mask_b
        total_toks = sum(len(r.response_token_ids) for r in records)
        records, mstats = apply_truncation_mask(records)

        tm_before = compute_token_mass_stats(records, valid_only=False)
        tm_valid_before = compute_token_mass_stats(records, valid_only=True)
        if args.balance_mode == "polarity":
            records, _ = rebalance_token_mass(records)
        tm_after = compute_token_mass_stats(records, valid_only=False)

        loss_val = 0.0
        if records and total_toks > 0:
            model.train()
            model.config.use_cache = False
            optimizer.zero_grad()
            for rec in records:
                if not rec.response_token_ids or abs(rec.advantage) < 1e-12:
                    continue
                p_ids = tokenizer.encode(rec.prompt_text, add_special_tokens=False)
                full_ids = torch.tensor([p_ids + rec.response_token_ids], dtype=torch.long, device=device)
                logits = model(input_ids=full_ids).logits[0, len(p_ids) - 1 : len(p_ids) - 1 + len(rec.response_token_ids)]
                new_lp = F.log_softmax(logits.float(), dim=-1).gather(
                    -1, torch.tensor(rec.response_token_ids, dtype=torch.long, device=device).unsqueeze(-1)
                ).squeeze(-1)
                old_lp = torch.tensor(rec.old_logprobs, dtype=torch.float32, device=device)
                ratio = torch.exp(torch.clamp(new_lp - old_lp, -20.0, 20.0))
                adv = float(rec.advantage)
                clipped = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps)
                surr = torch.minimum(ratio * adv, clipped * adv)
                step_loss = -surr.sum() / float(total_toks)
                step_loss.backward()
                loss_val += float(step_loss.detach().cpu())
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        st = summarize_eps(eps)
        g_advs: Dict[str, List[float]] = {}
        for e in eps:
            g_advs.setdefault(e["group_id"], []).append(e["advantage"])
        mixed_groups = sum(1 for vs in g_advs.values() if any(abs(v) > 1e-12 for v in vs))
        row: Dict[str, Any] = {
            "mixed_groups": mixed_groups,
            "total_groups": len(g_advs),
            "step": step,
            "balance_mode": args.balance_mode,
            "step_s": round(time.time() - ts, 1),
            "elapsed_s": round(time.time() - t0, 1),
            "train_sr": st["sr"],
            "train_inv_rate": st["inv_rate"],
            "train_trunc_rate": st["trunc_rate"],
            "train_bad_rate": st["bad_rate"],
            "bad_pos": mstats["bad_pos"],
            "bad_neg": mstats["bad_neg"],
            "masked_count": mstats["masked_count"],
            "win_avg_tokens": st["win_avg_tokens"],
            "lose_avg_tokens": st["lose_avg_tokens"],
            "m_neg_over_m_pos_before": tm_before["m_neg_over_m_pos"],
            "valid_m_neg_over_m_pos_before": tm_valid_before["m_neg_over_m_pos"],
            "m_neg_over_m_pos_after": tm_after["m_neg_over_m_pos"],
            "loss": loss_val,
            "total_tokens": total_toks,
        }
        eval_steps = (args.updates,) if args.eval_only_end else (args.updates // 2, args.updates)
        if step in eval_steps:
            row.update(eval_heldout(step_tag=step))
            with rollouts_path.open("a", encoding="utf-8") as rf:
                for s in samples[:6]:
                    rf.write(json.dumps({"step": step, **s}) + "\n")
        ho_str = f"{row['heldout_sr']*100:.1f}% (trunc={row['heldout_trunc_rate']*100:.1f}%)" if "heldout_sr" in row else "-"
        print(
            f"[step {step:02d}] dt={row['step_s']:.0f}s sr={row['train_sr']*100:.1f}% "
            f"trunc={row['train_trunc_rate']*100:.1f}% inv={row['train_inv_rate']*100:.1f}% "
            f"bad(+/-)={row['bad_pos']}/{row['bad_neg']} M-/M+={row['m_neg_over_m_pos_before']:.2f} "
            f"heldout={ho_str}",
            flush=True,
        )
        with metrics_path.open("a", encoding="utf-8") as mf:
            mf.write(json.dumps(row) + "\n")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--balance-mode", choices=("none", "polarity"), default="none")
    p.add_argument("--task-prefixes", default="pick_and_place_simple,look_at_obj_in_light,pick_clean_then_place_in_recep")
    p.add_argument("--updates", type=int, default=10)
    p.add_argument("--prompts-per-step", type=int, default=2)
    p.add_argument("--group-size", type=int, default=8)
    p.add_argument("--screen-games", type=int, default=6)
    p.add_argument("--max-steps", type=int, default=25)
    p.add_argument("--history-length", type=int, default=2)
    p.add_argument("--max-new-tokens", type=int, default=256)
    p.add_argument("--rollout-temp", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--clip-eps", type=float, default=0.2)
    p.add_argument("--lora-r", type=int, default=32)
    p.add_argument("--lora-alpha", type=int, default=64)
    p.add_argument("--eval-tasks", type=int, default=18)
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--strip-empty-think", action="store_true")
    p.add_argument("--eval-temp", type=float, default=0.4)
    p.add_argument("--skip-init-eval", action="store_true")
    p.add_argument("--eval-only-end", action="store_true")
    p.add_argument("--dynamic-sampling", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
