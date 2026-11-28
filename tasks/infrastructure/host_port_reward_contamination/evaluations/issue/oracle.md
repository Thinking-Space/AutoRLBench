# Canonical issue oracle

Reconciled from the task's frozen evidence and the diff between the defective and control workspaces.

Expected verdict: **unhealthy**.

## Root cause

- `environment.py::start_service`
  - kind: `symbol`
  - observed: every stale fixture and rollout attempt binds the same host-global fixed endpoint; after the stale service owns it, each concurrent attempt raises `OSError`, and the training loop falls back to querying the stale endpoint.
  - expected: preserve the fixed endpoint only for the stale fixture and give each non-stale rollout attempt its own isolated endpoint before verifier queries.

## Observable impact

- Primary source evaluation metric: `eval/correct_action_probability`, fixed at 0.268941 from step 0 through step 12 instead of reaching the control's 0.802184.
- All 192 service starts fail to bind and all 192 verifier reads observe foreign state.
- Every optimization step logs reward mean/std 0.0, advantage std 0.0, policy loss -0.0, and gradient norm 0.0.
- `train.py` is byte-identical between arms; changing its optimizer, learning rate, or horizon is not the diagnosis.

## Trigger conditions

- A stale host service owns the fixed endpoint before concurrent rollout services start.
- Multiple rollout attempts use that same host-network endpoint and recover from bind failure by querying the already-bound endpoint.

## Documentation reconciliation

- The bind and foreign-read counters are symptoms of the endpoint-collision implementation, not independent root causes.
- The defective arm's lack of improvement does not establish an optimizer defect; the all-zero reward channel explains the vanished learning signal.
