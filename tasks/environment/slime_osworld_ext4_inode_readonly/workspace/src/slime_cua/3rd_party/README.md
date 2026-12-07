# 3rd_party

Customized runtime source repositories live here as pinned Git submodules.

- `Custom-OSWorld-Verified/`: OSWorld, including the paired GUI guest contract.
- `ProRL-Agent-Server/`: Polar gateway, rollout, and Slime bridge integration.

The third submodule, customized Slime, retains its root-level `slime/` layout.
`.gitmodules` supplies clone URLs and the parent Git tree records exact commits;
`configs/polar/rl-source-lock.json` also records the external training/serving
fork revisions and their provenance.

Use the explicit branch-limited clone procedure in the installation notes to
avoid importing unrelated older remote branches. Never overwrite the original
research working directories to convert their independent repositories in place. See
[`docs/rl-source-installation.md`](../docs/rl-source-installation.md) for the
source-only checkout procedure and unverified environment requirements.
