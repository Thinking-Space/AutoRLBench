# Configuration

`polar.config` loads and validates the single `topology.yaml` that describes a
whole Polar deployment: one **rollout** server plus one or more **gateway**
nodes (each with its own inference backend). `TopologyConfig.load()` is the entry
point every `polar` command uses.

## Mental model

One file, two halves:

- `rollout:` — the central orchestrator that clients submit tasks to.
- `gateway:` — the worker fleet. `gateway.nodes[]` is a list; each entry is an
  independent gateway process with its own ports, worker pools, and inference
  endpoint.

The schema is **strict and immutable**: unknown keys are rejected
(`extra="forbid"`, so a typo fails fast) and every model is frozen after load.
Convenience defaulting fills the gaps — a blank `public_url` is derived from
`host:port` (mapping `0.0.0.0`/`::` → `127.0.0.1`), and `gateway.rollout_server_url`
falls back to `rollout.public_url` when omitted.

## Main files

- `topology.py`: the Pydantic models (`TopologyConfig`, `RolloutServiceConfig`,
  `GatewayConfig`, `GatewayNodeConfig`), `load()`, and the URL/selection helpers.
- `__init__.py`: package exports.

## Schema

**`rollout`** — `RolloutServiceConfig`

| field | type | default |
|---|---|---|
| `host` | str | `0.0.0.0` |
| `port` | int | `8080` |
| `public_url` | str | derived from `host:port` |
| `save_dir` | str? | `None` (no result persistence) |
| `dispatch_poll_interval_seconds` | float | `1.0` |
| `callback_grace_seconds` | float | `120.0` |
| `balancer_mode` | `legacy` \| `projected` \| unset | unset (→ `legacy`) |
| `balancer_projected_extra_admission` | int ≥ 0 \| unset | unset (→ node `max_init_workers`) |

`balancer_mode` selects session placement (`polar.rollout.balancer`):

- `legacy` (default, historical behaviour): the first score key is the last
  heartbeat's `run_inflight`; dispatch reservations are zeroed on every
  heartbeat; a node accepts sessions until
  `max_init + ready_buffer + max_run + max_postrun`. Bursts shorter than a
  heartbeat interval pile onto the nodes that looked idle at their last
  heartbeat.
- `projected`: the first score key is the node's promised run demand
  `(init_queue + init_inflight + ready + run_inflight + reservations) / max_run`.
  Reservations survive heartbeats: they are released on a failed/cancelled
  dispatch, confirmed on gateway accept, and dropped once a heartbeat received
  ≥5 s after the accept reflects the session (in-flight reservations older than
  300 s are treated as leaked). A node additionally stops accepting once that
  demand reaches `max_run + balancer_projected_extra_admission`; overflow waits
  in the rollout server's central admission loop and binds to whichever node
  frees first. All legacy limits (total sessions, postrun backlog, health,
  draining) still apply. Placement only: which tasks run, their metadata and
  execution budgets are unchanged.

The environment variables `POLAR_ROLLOUT_BALANCER_MODE` and
`POLAR_ROLLOUT_BALANCER_PROJECTED_EXTRA_ADMISSION` override the topology values
in the rollout-server process only. Prefer them when gateway hosts load the same
topology file but may run an older build: because the schema is strict, an older
build rejects a topology that contains the new keys. The effective mode is logged
at startup (`Rollout balancer mode=...`). Placement decisions are exported as
rate-limited `Rollout balancer decision ...` lines
(`POLAR_BALANCER_DECISION_LOG_PER_SECOND`, default `2`, `0` disables) and a
`Rollout balancer summary ...` line per window
(`POLAR_BALANCER_SUMMARY_INTERVAL_SECONDS`, default `30`, `0` disables).

**`gateway`** — `GatewayConfig`

| field | type | default |
|---|---|---|
| `heartbeat_interval_seconds` | int | `30` |
| `rollout_server_url` | str? | `rollout.public_url` |
| `nodes` | list | **required**, ≥1, unique ids |
| `completion_persistence` | block | `enabled` |

`completion_persistence` controls the async on-disk capture of model calls:
`enabled` (`true`), `max_field_bytes` (`1048576`), `queue_size` (`1024`).

**`gateway.nodes[]`** — `GatewayNodeConfig`

| field | type | default |
|---|---|---|
| `id` | str | hostname (must be unique) |
| `host` / `port` | str / int | `0.0.0.0` / `8081` |
| `public_url` | str | derived from `host:port` |
| `model_served` | str | `""` |
| `inference.engine` | `sglang` \| `vllm` | `sglang` |
| `inference.base_url` | str | `http://127.0.0.1:8000` |
| `max_init_workers` | int | `4` |
| `max_run_workers` | int | `2` |
| `max_postrun_workers` | int | `4` |
| `default_runtime` | `RuntimeSpec`? | `None` |

## Example

```yaml
rollout:
  host: 127.0.0.1
  port: 8080
  public_url: http://127.0.0.1:8080
  save_dir: ./rollout_results

gateway:
  heartbeat_interval_seconds: 30
  nodes:
    - id: localhost-node-01
      host: 127.0.0.1
      port: 8100
      public_url: http://127.0.0.1:8100
      model_served: Qwen/Qwen3.5-4B
      max_init_workers: 8
      max_run_workers: 4
      max_postrun_workers: 4
      inference:
        engine: sglang   # or vllm
        base_url: http://127.0.0.1:8000
```

## Reachable URLs and multi-node

`public_url`s must be reachable by whoever calls them: the rollout server calls
each node's `public_url`; each node calls back to `rollout_server_url` and its
own `inference.base_url`. Locally the derived `127.0.0.1` URLs work; for
multi-host deployments set explicit reachable URLs.

`polar serve_gateway` requires `--node-id` when the topology has more than one
node, so a gateway process always starts with the right ports, worker limits,
and inference endpoint.
