"""PoC 1 (vLLM only, no verl).

Question: with vLLM 0.17's native KV offloading enabled, does the CPU-side store
survive `reset_prefix_cache(reset_connector=True)` -- the exact call verl makes after
every weight update -- and keep serving KV blocks that were computed with OLD weights?

Method (one engine, in-process):
  1. theta0: generate prompt P (KV blocks get offloaded to CPU).
  2. reset_prefix_cache(reset_connector=True); generate P again.
     -> num_cached_tokens > 0 means the store survived the reset.
  3. Repeat R rounds: perturb the weights in place (stand-in for a training step),
     reset exactly like verl, then
        B = generate(P)                      # what a rollout would get
        C = generate(P, cache_salt=unique)   # ground truth: nothing cached, new weights
     If the reset really invalidated everything, B == C (cached == 0).
     If stale KV is served, B != C and the gap grows as the weights drift away from theta0.

Run with --offload 0 for the control arm (plain prefix cache only).
"""

import argparse
import json
import os
import time

import torch

QUESTION = (
    "A bakery sells three kinds of bread. On Monday it baked 148 loaves of sourdough, "
    "96 loaves of rye and 212 loaves of white bread. Each sourdough loaf sells for 7 dollars, "
    "each rye loaf for 6 dollars and each white loaf for 4 dollars. By closing time the bakery "
    "had sold three quarters of the sourdough, two thirds of the rye and all but 37 of the white "
    "loaves. Unsold sourdough and rye are donated, and unsold white bread is sold the next morning "
    "at half price, when 29 of those loaves are bought. The bakery also paid 310 dollars for flour, "
    "85 dollars for electricity and 240 dollars in wages for Monday. How much profit did the bakery "
    "make from Monday's bread, counting the half-price sales on Tuesday morning? "
    "Let's think step by step and output the final answer after \"####\"."
)
PUMP_QUESTION = "Tom has 3 boxes with 12 pencils each and gives away 7 pencils. How many pencils are left?"


def perturb_weights(worker, scale: float, seed: int) -> dict:
    """In-place random-walk step on every weight matrix (runs inside the vLLM worker)."""
    model = worker.model_runner.model
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    n = 0
    with torch.no_grad():
        for _, p in model.named_parameters():
            if p.ndim < 2:
                continue
            std = p.detach().float().std().item()
            noise = torch.randn(p.shape, generator=gen, dtype=torch.float32) * (scale * std)
            p.add_(noise.to(device=p.device, dtype=p.dtype))
            n += 1
    return {"perturbed_tensors": n}


def weight_fingerprint(worker) -> float:
    model = worker.model_runner.model
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.ndim == 2 and "layers.0." in name:
                return float(p.detach().float().abs().sum().item())
    return float("nan")


def store_size(llm):
    """Best-effort peek at the offloading manager (in-process engine only)."""
    try:
        core = llm.llm_engine.engine_core.engine_core
        conn = core.scheduler.connector
        if conn is None:
            return None
        sched = getattr(conn, "connector_scheduler", None)
        mgr = getattr(sched, "manager", None)
        for holder in (mgr, getattr(mgr, "backend", None), getattr(mgr, "policy", None)):
            for attr in ("blocks", "_blocks", "block_statuses"):
                obj = getattr(holder, attr, None)
                if obj is not None and hasattr(obj, "__len__"):
                    return {"where": f"{type(holder).__name__}.{attr}", "n": len(obj)}
        return {"where": type(mgr).__name__, "n": None}
    except Exception as exc:  # noqa: BLE001 - introspection only
        return {"error": repr(exc)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--offload", type=int, default=1, help="1: kv_offloading_size set, 0: control")
    ap.add_argument("--sleep", type=int, default=0, help="1: sleep(level=1)/wake_up around each weight change")
    ap.add_argument("--rounds", type=int, default=6)
    ap.add_argument("--scale", type=float, default=0.004, help="per-round noise, relative to each tensor's std")
    ap.add_argument("--gpu-mem", type=float, default=0.55)
    ap.add_argument("--dtype", default="auto", help="float32 removes the bf16 rounding floor from the comparison")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    import vllm
    from vllm import LLM, SamplingParams

    kwargs = dict(
        model=args.model,
        gpu_memory_utilization=args.gpu_mem,
        max_model_len=2048,
        enable_prefix_caching=True,
        seed=0,
        dtype=args.dtype,
        # vLLM 0.17 refuses to start the OffloadingConnector unless the hybrid KV cache manager is off
        # ("Connector OffloadingConnector does not support HMA ..."); set in both arms for parity.
        disable_hybrid_kv_cache_manager=True,
    )
    if args.offload:
        kwargs.update(kv_offloading_size=2.0, kv_offloading_backend="native")
    if args.sleep:
        kwargs.update(enable_sleep_mode=True)
    llm = LLM(**kwargs)
    tok = llm.get_tokenizer()

    def chat_ids(q):
        return tok.apply_chat_template([{"role": "user", "content": q}], add_generation_prompt=True, tokenize=True)

    P = list(chat_ids(QUESTION))
    Q = list(chat_ids(PUMP_QUESTION))

    def gen(ids, salt=None, max_tokens=32):
        prompt = {"prompt_token_ids": ids}
        if salt is not None:
            prompt["cache_salt"] = salt
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, logprobs=20, seed=0)
        out = llm.generate([prompt], sp, use_tqdm=False)[0]
        o = out.outputs[0]
        first = {int(t): float(lp.logprob) for t, lp in o.logprobs[0].items()}
        chosen = [float(d[t].logprob) for d, t in zip(o.logprobs, o.token_ids)]
        return {
            "cached": out.num_cached_tokens,
            "token_ids": [int(t) for t in o.token_ids],
            "chosen_logprobs": chosen,
            "first_top": first,
            "text": o.text,
        }

    def pump():
        gen(Q, salt=f"pump-{time.time_ns()}", max_tokens=8)

    def compare(a, b):
        common = set(a["first_top"]) & set(b["first_top"])
        d_first = max(abs(a["first_top"][t] - b["first_top"][t]) for t in common) if common else float("nan")
        same_prefix = 0
        for x, y in zip(a["token_ids"], b["token_ids"]):
            if x != y:
                break
            same_prefix += 1
        n = same_prefix
        d_chosen = (
            sum(abs(x - y) for x, y in zip(a["chosen_logprobs"][:n], b["chosen_logprobs"][:n])) / n if n else float("nan")
        )
        return {
            "first_token_top20_max_abs_dlogp": d_first,
            "same_tokens_prefix": same_prefix,
            "of": min(len(a["token_ids"]), len(b["token_ids"])),
            "mean_abs_dlogp_on_shared_prefix": d_chosen,
        }

    NUDGE = list(tok.encode("Hi"))[:2]

    def nudge():
        """A request too short to fill a 16-token block: it steps the engine (so offload jobs that are
        still in flight get collected and their blocks unpinned) without creating new offload jobs."""
        llm.generate([{"prompt_token_ids": NUDGE}], SamplingParams(temperature=0.0, max_tokens=2), use_tqdm=False)

    reset_log = []

    def do_reset():
        """verl's call. Retried after a nudge when vLLM reports that pinned blocks blocked the *local*
        reset, so that a hit afterwards can only come from the CPU-side store."""
        for attempt in range(1, 9):
            nudge()
            ok = bool(llm.reset_prefix_cache(reset_connector=True))
            if ok:
                break
        reset_log.append({"attempts": attempt, "returned": ok})
        return ok

    rec = {
        "vllm_version": vllm.__version__,
        "arm": {"offload": args.offload, "sleep": args.sleep, "scale": args.scale, "rounds": args.rounds, "dtype": args.dtype},
        "prompt_tokens": len(P),
        "full_16tok_blocks": len(P) // 16,
    }

    # --- theta0 -------------------------------------------------------------
    a_fresh = gen(P, salt="theta0-fresh")
    a = gen(P)
    pump()
    a_local = gen(P)
    rec["theta0"] = {
        "first_cached": a["cached"],
        "second_cached_local_hit": a_local["cached"],
        "floor_local_hit_vs_first": compare(a, a_local),
        "floor_salted_vs_first": compare(a, a_fresh),
        "text": a["text"],
        "store_before_reset": store_size(llm),
    }
    ok = do_reset()
    pump()
    a_ext = gen(P)
    rec["theta0_after_reset"] = {
        "reset_returned": ok,
        "cached_after_reset": a_ext["cached"],
        "floor_vs_first": compare(a, a_ext),
        "store_after_reset": store_size(llm),
    }

    # --- drift rounds ---------------------------------------------------------
    rec["rounds"] = []
    fp0 = llm.collective_rpc(weight_fingerprint)[0]
    for r in range(1, args.rounds + 1):
        if args.sleep:
            nudge()
            llm.sleep(level=1)
            llm.wake_up()
        info = llm.collective_rpc(perturb_weights, args=(args.scale, 1000 + r))[0]
        fp = llm.collective_rpc(weight_fingerprint)[0]
        ok = do_reset()  # what verl does right after update_weights
        b = gen(P)  # rollout-like request
        c = gen(P, salt=f"fresh-round-{r}")  # nothing cached, current weights
        rec["rounds"].append(
            {
                "round": r,
                "weights_changed": fp != fp0,
                "reset_returned": ok,
                "reset_attempts": reset_log[-1]["attempts"],
                "rollout_cached_tokens": b["cached"],
                "fresh_cached_tokens": c["cached"],
                "rollout_vs_fresh": compare(b, c),
                "fresh_vs_theta0": compare(a, c),
                "rollout_text": b["text"][:160],
                "fresh_text": c["text"][:160],
                **info,
            }
        )
        pump()

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as fh:
        json.dump(rec, fh, indent=2, ensure_ascii=False)

    print("\n================ SUMMARY ================")
    print(f"vLLM {rec['vllm_version']}  arm={rec['arm']}  prompt={len(P)} tokens ({len(P) // 16} full blocks)")
    t0 = rec["theta0"]
    print(f"theta0: first cached={t0['first_cached']}  second (local hit) cached={t0['second_cached_local_hit']}")
    print(f"        floor local-hit vs first: {t0['floor_local_hit_vs_first']}")
    t1 = rec["theta0_after_reset"]
    print(f"after reset(reset_connector=True) on theta0: returned={t1['reset_returned']} cached={t1['cached_after_reset']}")
    print(f"        store before={t0['store_before_reset']} after={t1['store_after_reset']}")
    print(f"        floor local-hit vs first: {t0['floor_local_hit_vs_first']}")
    print(f"        floor after-reset vs first: {t1['floor_vs_first']}")
    print("reset returned / attempts per round:", [(x["reset_returned"], x["reset_attempts"]) for x in rec["rounds"]])
    print("round | cached | stale-vs-fresh: first-tok max|dlogp|, mean|dlogp| chosen, same tokens || drift fresh-vs-theta0: first-tok, mean")
    for x in rec["rounds"]:
        rv, ft = x["rollout_vs_fresh"], x["fresh_vs_theta0"]
        print(
            f"{x['round']:5d} | {str(x['rollout_cached_tokens']):>6} | "
            f"{rv['first_token_top20_max_abs_dlogp']:>10.5f} {rv['mean_abs_dlogp_on_shared_prefix']:>10.5f} "
            f"{rv['same_tokens_prefix']:>3}/{rv['of']:<3} || "
            f"{ft['first_token_top20_max_abs_dlogp']:>9.5f} {ft['mean_abs_dlogp_on_shared_prefix']:>9.5f} {ft['same_tokens_prefix']:>3}/{ft['of']:<3}"
        )

if __name__ == "__main__":
    main()
