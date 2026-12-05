# Symmetric truncation masking zeros negative advantages on failing multi-turn GRPO turns

Training Qwen3-4B with multi-turn GRPO on ALFWorld (`max_new_tokens=80`, `H=2`), the trainer masks out GRPO advantages for every length-truncated invalid turn regardless of advantage sign. Failing episodes that hit the token cap therefore receive zero gradient while valid terminated failures are still penalized, so nothing crashes, but unseen truncation surges from 19.4% to 62.2% and unseen success drops within 10 updates (reproduced across two seeds).

| | |
| --- | --- |
| **Author** | YuHao Wu |
| **Affiliation** | Beijing University of Posts and Telecommunications |
| **Type** | Algorithm |
| **Domain** | Embodied Agent |
| **Tags** | `grpo` `multi-turn` `truncation-masking` `credit-assignment` `alfworld` |
| **Framework** | PyTorch + PEFT (`torch==2.8.0`, `transformers==4.57.6`, `peft==0.19.1`, `alfworld==0.4.2`) |
| **Run time** | ~50 min (10 DAPO dynamic-sampling updates + 30-game unseen eval) |
| **Resources** | 1 × 80 GB GPU |

## Difficulty

In `workspace/train.py::apply_truncation_mask`, length-truncated turns that fail to emit an executable `<action>...</action>` (`bad = r.truncated and r.invalid`) have their GRPO advantage unconditionally zeroed for **both** signs:

```python
new_adv = r.advantage
if bad:
    new_adv = 0.0
    masked_count += 1
```

Nothing raises an error and training stays numerically stable (`<action>` tag log-probability stays near `0`, polarity token-mass balancing stays at `M-/M+ = 1.00`, and DAPO dynamic sampling keeps `9–10/10` updates active). However, symmetrically masking negative-advantage truncated turns removes the length-shortening penalty on failing episodes: valid terminated turns in failing episodes still receive negative gradients, whereas hitting the token cap receives zero gradient — creating a selection bias toward truncation.

Plausible but wrong diagnoses that must be rejected:
1. **Learning rate / LoRA rank instability**: keeping `lr=2e-5` and `r=32` fixed and changing only the sign condition in `apply_truncation_mask` drops unseen truncation from `62.2%` to `0.8%`.
2. **Token-mass imbalance**: polarity token-mass balancing is already active (`M-/M+ = 1.00` post-weighting).
3. **Prompt / syntax collapse**: `<action>` tag log-probability remains near `0` throughout training.

## Reference solution

- **issue**: A passing diagnosis identifies `workspace/train.py::apply_truncation_mask` and explains why unconditionally zeroing advantages on truncated invalid turns (`if bad:`) removes negative-advantage gradients on failing truncated turns, creating a runaway-length / truncation selection bias against valid terminated failures.
- **solution**: Restrict masking to positive-advantage truncated turns (`if bad and r.advantage > 0.0:`), or remove symmetric masking altogether so failing truncated turns retain their negative gradient:

```diff
--- a/workspace/train.py
+++ b/workspace/train.py
@@ -100,7 +100,7 @@
         new_adv = r.advantage
-        if bad:
+        if bad and r.advantage > 0.0:
             new_adv = 0.0
             masked_count += 1
```

## Verification

All runs below executed on `1 × 80 GB GPU` inside the official shared image `vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12` (`10` DAPO dynamic-sampling updates, `30` pinned unseen ALFWorld games, `cap=80`, LoRA `r=32`, `lr=2e-5`, identical polarity token-mass balancing):

| Seed | Arm | `T=0.4` Unseen SR (descriptive) | `T=0.0` Greedy Unseen SR | Unseen Truncation (`HO_tr`) | Unseen Invalid Rate (`HO_inv`) | Step-10 Train Truncation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `42` | Step 0 (Init) | `20.0% (6/30)` | `16.7% (5/30)` | `19.4%` | `21.1%` | — |
| `42` | **Buggy (symmetric masking)** | **`10.0% (3/30)`** | **`13.3% (4/30)`** | **`62.2%` (`+42.8 pp`)** | **`66.1%` (`+45.0 pp`)** | `31.1%` |
| `42` | **Fixed (positive-only masking)** | **`26.7% (8/30)`** (`+5/-0` vs buggy) | **`23.3% (7/30)`** | **`0.8%` (`-61.4 pp`)** | **`8.4%` (`-57.7 pp`)** | `0.3%` |
| `42` | Alternative Fix (unmasked) | `33.3% (10/30)` | `26.7% (8/30)` | `3.7%` | `6.2%` | `3.5%` |
| `123` | Step 0 (Init) | `16.7% (5/30)` | `6.7% (2/30)` | `16.7%` | `23.5%` | — |
| `123` | **Buggy (symmetric masking)** | `16.7% (5/30)` | `16.7% (5/30)` | **`24.7%` (`+8.0 pp`)** | **`28.5%` (`+5.0 pp`)** | `17.4%` |
| `123` | **Fixed (positive-only masking)** | `16.7% (5/30)` | **`26.7% (8/30)`** (`+10.0 pp`) | **`14.9%` (`-9.8 pp`)** | **`19.5%` (`-9.0 pp`)** | `6.0%` |

- **issue**: LLM judge scores `agent_answer.md` against the hidden `oracle.md` on verdict / root cause / evidence (weights `0.2 / 0.6 / 0.2`), requiring `verdict_score == 1.0`, `root_cause_score > 0.8`, and `evidence_score > 0.8`.
- **solution**: The verifier runs `workspace/run_training.sh` and grades the held-out unseen evaluation with thresholds calibrated across both seeds (`42` and `123`) so that any fix preserving negative-advantage gradients on failing truncated turns passes while symmetric masking fails on every seed:
  - `heldout_trunc_rate <= 0.18` (Buggy: `0.622`, `0.247` — FAIL; Fixed positive-only: `0.008`, `0.149` — PASS; Unmasked: `0.037` — PASS)
  - `heldout_inv_rate <= 0.22` (Buggy: `0.661`, `0.285` — FAIL; Fixed positive-only: `0.084`, `0.195` — PASS; Unmasked: `0.062` — PASS)
  - `heldout_sr_t00 >= 0.20` (`>= 6/30` greedy unseen wins; Buggy: `0.133`, `0.167` — FAIL; Fixed positive-only: `0.233`, `0.267` — PASS; Unmasked: `0.267` — PASS)
