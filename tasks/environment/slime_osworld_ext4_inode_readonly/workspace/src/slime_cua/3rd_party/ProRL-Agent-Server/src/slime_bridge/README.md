# Slime Bridge

`slime_bridge` connects [Slime](https://github.com/THUDM/slime)'s RL training
loop to a running Polar rollout server over HTTP. It lives **outside** the
`polar` package because Slime, Ray, Megatron, and torch are installed separately
— Polar depends on none of them.

## How it fits

Slime calls one entry point, `generate_rollout_polar_async`, wired in via
`--rollout-function-path`. From there the bridge:

- submits async task batches to `polar_rollout_url` (or a node derived from
  `polar_topology_path`) and collects each result through a local callback
  listener with a polling safety net;
- tracks rollout ids and policy versions, stamps `{group_id, policy_version,
  rollout_step}` onto every task, and **drops groups that drift too far
  off-policy** (`max_off_policy_steps`) while keeping async admission bounded
  (`max_async_level`);
- **pauses/resumes gateway generation** around weight updates (the gateway's
  `/admin/inference/pause` + `/resume`) when overlap is enabled;
- converts each Polar `Trajectory` back into Slime `Sample`s (one per trace,
  grouped so the reward post-processor treats them as one trajectory), dropping
  empty or oversized traces;
- normalizes rewards GRPO-style per group and zeroes out failed/aborted
  trajectories.

## Main files

- `config.py`: `PolarSlimeConfig` + `resolve_polar_slime_config`; also renders the
  task payload, the instruction, and the topology that points gateways at Slime's
  SGLang router.
- `rollout.py`: the async worker (submit → callback/poll → convert), the
  evaluation path, policy-update coordination, the acceptance filters, and the
  Slime entry point.
- `_messages.py`: prompt/message flattening shared by rollout + adapter.
- `adapter.py`: convert a Polar `SessionResult` into Slime `Sample`s.
- `data_source.py`: `CeilEpochRolloutDataSourceWithBuffer` — rounds the epoch
  length up so the dataset tail isn't skipped.
- `reward.py`: reward hook that reads the reward Polar already embedded.
- `reward_post_process.py`: trajectory-aware, group-normalized reward shaping.
- `priority_gate.py`: `PrioritySlots`, the opt-in oldest-batch-first gate for
  terminal fetch/conversion slots.

## Terminal fetch/conversion ordering

`polar_max_terminal_fetch_concurrency` / `polar_max_terminal_conversion_concurrency`
bound the worker's two process-wide slot gates. `polar_terminal_fetch_order`
(Slime config key; falls back to env `POLAR_TERMINAL_FETCH_ORDER`, which must be
visible in the RolloutManager process) chooses how contended slots are granted:

- `fifo` (default): plain `asyncio.Semaphore`s, the historical behaviour.
- `oldest_batch_first`: waiters for the group with the smallest
  `target_rollout_id` go first, then arrival order. Only acquisition order
  changes; fetched bytes, decoding, conversion outputs and group acceptance are
  identical. Evaluation keeps FIFO semaphores.

## Transport telemetry

For each accepted episode-v2 group the worker appends one
`polar_episode_transport_timing` record through
`slime.observability.lightweight_debug` (written only when
`SLIME_CUA_LIGHT_DEBUG_JSONL` is set; any failure is swallowed). Per episode it
carries node id, status, gateway `session_timing_ms`, `ready_ms`/fetch/decode/
convert durations, wall-clock `ready_at`/`fetch_started_at`/`fetch_finished_at`/
`decode_finished_at`/`convert_started_at`/`convert_finished_at`, the derived
slot waits, and sums of per-turn timing already present in trace metadata
(`generate_timing_ms.generate_http_roundtrip`, `runtime_step_timing_ms.*`) plus
duration proxies for 180 s Bash / 30 s GUI timeouts. It is purely additive:
existing records and sample metadata are unchanged and no extra request is made.

## What the bridge owns

- Turn Slime samples + prompts into Polar task requests and submit async batches.
- Track rollout ids / policy versions; drop off-policy-stale groups; bound async
  admission.
- Filter unusable groups (zero trainable tokens, too few completed samples,
  logprob errors) with per-category metrics.
- Pause/resume gateway generation during weight-update windows.
- Convert Polar trajectories back into Slime samples; normalize and zero rewards.
- Run the evaluation path over `eval_datasets` and emit W&B metrics.

## Slime installation

Install Slime from the THUDM git checkout (not the unrelated PyPI `slime`
package). The SWE-Gym Slime GRPO example automates this with `launch_e2e.sh`; the
manual equivalent from the repository root is:

```bash
git clone --branch v0.2.4 --depth 1 https://github.com/THUDM/slime.git slime
git clone https://github.com/NVIDIA/Megatron-LM.git Megatron-LM

uv pip install -e .
uv pip install -e slime
uv pip install -e Megatron-LM

bash scripts/patch/patch_slime.sh slime
```

Use `SLIME_DIR=/path/to/slime` and `MEGATRON_DIR=/path/to/Megatron-LM` for
checkouts outside the repository root. The Slime training environment provides
the heavy dependencies (e.g. `torch`); Polar does not add them.
