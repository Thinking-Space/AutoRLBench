# Sanitized WIP source provenance

This branch is an independent, clean-history WIP snapshot prepared on 2026-09-25.
It intentionally does not inherit the earlier Git history, which contains
credential literals that must not be republished through this branch.

- Source repository: https://git.example.invalid/rl/Custom-OSWorld-Verified
- Source baseline commit: `05c573607d456ff36e780b66f36cd6e2ec1d964e`
- Upstream project: https://github.com/xlang-ai/OSWorld
- Original Apache-2.0 `LICENSE`, copyright headers, and attributions are retained.

The root snapshot preserves the source baseline with Thunderbird settings
replaced by empty local configuration slots and embedded Azure SAS signatures
replaced by the required `OSWORLD_BLOB_SAS_TOKEN` environment variable.
Subsequent commits preserve the existing bounded GUI execution, fresh-guest
contract installation, and slide-evaluation WIP changes.

Old source worktrees and existing remote branches are not rewritten. This is
source archival, not a production deployment or runtime approval. Existing tests
are retained, but no new tests, pytest, training, services, or GPU runs were part
of publication.
