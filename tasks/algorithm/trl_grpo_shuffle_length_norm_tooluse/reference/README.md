# Reference material

- `platform_replay_finding.json` — the platform-hardware replay evidence
  collected on 2026-12-02/03 (h800 BATCH replay of agent-repaired
  workspaces, seed 42) behind the solution tier's recalibrated pass
  threshold. The author's original `0.92` threshold was calibrated on an
  RTX 4080 Laptop (fix-both controls `0.9922` / `0.9844`) and proved
  unreachable on the evaluation fleet: even the step-0 greedy held-out
  evaluation differs between the two GPUs (`0.5625` vs `0.5156`), and the
  30-step trajectories diverge accordingly. On h800, two independent
  functionally complete repairs both converge deterministically to
  `103/128 = 0.8047` while nine independent loss-only partial repairs all
  land at `41/128 = 0.3203`, so the threshold was recalibrated to
  `0.796875` (`>= 102/128`) — one row below the observed complete-fix
  outcome, 61 rows above the partial-repair outcome.
