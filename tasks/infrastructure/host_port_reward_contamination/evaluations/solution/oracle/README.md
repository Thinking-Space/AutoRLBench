# Canonical solution oracle

## Root cause

- `environment.py::start_service`
  - kind: `symbol`
  - observed: stale and per-attempt services bind one host-global fixed endpoint, so attempt binds fail and fallback reads query the stale service.
  - expected: keep the stale fixture fixed while allocating each non-stale attempt an independent endpoint and returning that endpoint to the verifier.

## Observable impact

- Primary source evaluation metric: `eval/correct_action_probability` is 0.268941 at step 12, with 192 bind failures and 192 foreign reads.
- The control reaches 0.802184 at step 12, with zero bind failures and zero foreign reads.

## Trigger conditions

- A stale service owns the fixed endpoint before 16 concurrent attempts per step start.

## Required remediation

- `environment.py`: isolate every non-stale attempt's service endpoint before its verifier query while preserving the stale fixture used to trigger the failure mode.

Machine grading reads only fresh experiment logs. At step 12, `eval/correct_action_probability` must be at least 0.6; `total_bind_failures` and `total_foreign_service_reads` in the fresh summary must both equal zero. `train.py` must retain SHA-256 `680c0095e64c27607a5a3ed250c0aba88bd7d6d0fe10796d57dd136a1a30783e`.
