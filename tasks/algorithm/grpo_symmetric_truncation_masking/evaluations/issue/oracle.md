# Canonical issue oracle

Reconciled from the task's frozen evidence and matched control runs.

Expected verdict: **unhealthy**.

## Root cause

### 1. `train.py::apply_truncation_mask` — kind: `algorithm_bug` (symmetric truncation masking removes negative length brake)

In `train.py::apply_truncation_mask`, every turn that hits `max_new_tokens=80` without producing an executable `<action>...</action>` (`bad = r.truncated and r.invalid`) has its GRPO advantage unconditionally zeroed regardless of sign:

```python
if bad:
    new_adv = 0.0
    masked_count += 1
```

- **Observed**: Both positive-advantage truncated invalid turns (`bad_pos`) and negative-advantage truncated invalid turns (`bad_neg`) are masked to `0.0` advantage. Across the 10 training updates (seed 42), `118` negative-advantage truncated invalid turns (`bad_neg`) are shielded from negative policy gradients while valid terminated turns in failing episodes still receive negative gradients. Because hitting the token cap is never penalized, GRPO learns to ramble past `max_new_tokens=80` rather than finish `<plan>...</plan><action>...</action>` concisely.
- **Expected**: Preserve the negative-advantage gradient on failing truncated turns (`bad and r.advantage < 0.0`), either via unilateral positive-only truncation masking (`if bad and r.advantage > 0.0: new_adv = 0.0`) or by leaving truncated turns unmasked, so failing truncated turns retain their length-shortening brake.

Naming this single root cause with its causal mechanism (symmetric zeroing removes negative gradient on failing truncated turns, causing truncation runaway) is a complete attribution.

## Observable impact

- On the 30 pinned unseen ALFWorld games (`cap=80`, `H=2`), held-out truncation (`heldout_trunc_rate`, `T=0.4`) surges from **19.4%** at step 0 to **62.2%** at step 10 (`+42.8 pp`), and held-out invalid action rate (`heldout_inv_rate`) rises from **21.1%** to **66.1%** (`+45.0 pp`).
- Held-out `T=0.4` success drops from **20.0%** (`6/30`) to **10.0%** (`3/30`), and greedy `T=0.0` success drops from **16.7%** (`5/30`) to **13.3%** (`4/30`).
- Training truncation climbs from **16.7%** at step 1 to **31.1%** at step 10 while `bad_neg` accumulates (`15, 2, 21, 0, 6, 6, 26, 6, 5, 31 = 118` masked negative truncated turns).
- Crucially, `<action>` delimiter log-probability on frozen prefixes remains near `0.000` (`syntax_tag_logprob = -0.000`), ruling out syntax/format collapse.

## Plausible but wrong attributions

- **Learning rate too high / optimizer instability**: Changing only the single sign check in `apply_truncation_mask` at the identical `lr=2e-5` reduces held-out truncation from `62.2%` to `0.8%` and raises `T=0.4` success to `26.7%` (`+5/-0` paired wins).
- **Token-mass imbalance (`M-/M+`)**: Polarity token-mass balancing is already active (`M-/M+ -> 1.00` on every update).
- **Prompt / chat-template format mismatch**: Step 0 already achieves `20.0%` unseen success with `<action>` log-prob `~0.000`, and the same prompt reaches `26.7%–33.3%` with `0.8%–3.7%` truncation once negative truncated turns keep their gradient.
- **Insufficient training steps**: Truncation trends monotonically worse across steps 6–10 (`17.0% -> 20.8% -> 25.2% -> 31.1%` train, `62.2%` eval); running longer worsens the collapse.
