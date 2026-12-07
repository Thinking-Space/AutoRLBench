# slime_cua

Workspace for OSWorld / CUA rollout and RL training notes.

> **2026-09-25 research WIP snapshot, not a tested release.** The original
> implementation and existing tests are preserved without behavior fixes.
> Publication does not authorize training, deployment, or reuse of historical
> live-approval receipts. See the [WIP limitations](docs/rl-wip-snapshot-20260925.md)
> and [source checkout / installation notes](docs/rl-source-installation.md).
> The runtime descriptions and evidence below describe historical work.

Current implementation focus: **rollout-only** CPU/GPU cooperation through
Azure Relay under Polar, using the current machine as the GPU node and `cpu-0`
as the CPU/OSWorld node.  The model target is
`Qwen/Qwen3-VL-4B-Thinking` (not the older Qwen3.5 text/VL setup).

The first real end-to-end rollout has been validated through Azure Relay:
GPU SGLang (`Qwen/Qwen3-VL-4B-Thinking`) → CPU Polar gateway → OSWorld Docker
VM → OSWorld `mm_agents/qwen3vl_agent.py` → Polar `prefix_merging` +
`OSWorldEvaluator`.  See `docs/relay_polar_rollout_runbook.md` for exact
commands and evidence.

The current-machine 8×B200 MAGE Hybrid GRPO launch (361 no-GDrive tasks,
remote CPU-only gateways) is documented in
[`docs/local_b200_grpo_runbook.md`](docs/local_b200_grpo_runbook.md).

Important runtime note: the GPU SGLang launcher applies Polar's token-id patch
before serving.  Without `input_token_ids` and per-token `token_id` fields,
real SGLang completions contain logprobs but cannot be reconstructed by
`prefix_merging`.

## Structure

```text
.
├── docs/                         # Design and architecture documents
│   ├── osworld_rl_polar_proposal.md
│   ├── relay_polar_rollout_runbook.md
│   └── vm_rollout_architecture.md
├── slime/                        # Pinned customized Slime submodule
├── configs/polar/                # Polar topology + Relay port defaults
├── scripts/relay/                # Azure Relay HC + azbridge helpers
├── scripts/polar/                # SGLang/Polar rollout smoke scripts
├── src/slime_cua/polar/          # Polar import_path plugins for OSWorld
└── 3rd_party/                    # Pinned customized runtime submodules
    ├── Custom-OSWorld-Verified/  # OSWorld / paired GUI guest implementation
    └── ProRL-Agent-Server/       # Polar / Slime bridge implementation
```

## Third-party code

The three paths above are Git submodules at exact customized revisions, not
interchangeable upstream clones. Follow the branch-limited submodule checkout
recipe in the [installation notes](docs/rl-source-installation.md): existing
private remotes can retain unrelated old branches outside the clean WIP ancestry.
Do not use `git submodule update --remote` to silently upgrade the combination.

The RL-specific mage-vl training fork and OV2 SGLang serving fork are external
checkouts, pinned with the nested dependencies in
[`configs/polar/rl-source-lock.json`](configs/polar/rl-source-lock.json).
The lock is source metadata, **not an implemented environment bootstrap**;
follow the installation notes and do not run old site launchers as a generic
fresh-clone recipe.
