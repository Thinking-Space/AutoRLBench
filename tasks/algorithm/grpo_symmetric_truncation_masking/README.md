# Symmetric truncation masking removes negative length brake in multi-turn GRPO

In multi-turn GRPO on ALFWorld (`Qwen3-4B`, `max_new_tokens=80`, `H=2`), symmetrically zeroing advantages for all length-truncated invalid turns (`Mask-A`) removes the negative length brake on failing episodes, driving unseen truncation from `19.4%` to `62.2%` (`+42.8 pp`) and dropping unseen success within 10 updates; preserving negative-advantage gradients on failing truncated turns eliminates the collapse across two independent seeds.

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

## Defect Summary

In `workspace/train.py::apply_truncation_mask`, length-truncated turns that fail to emit an executable `<action>...</action>` (`bad = r.truncated and r.invalid`) have their GRPO advantage unconditionally zeroed for **both** signs:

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

While masking positive-advantage truncated turns prevents lucky wins from reinforcing runaway length, **symmetrically masking negative-advantage truncated turns (`bad_neg`) removes the length-shortening penalty on failing episodes**. Valid terminated turns in failing episodes still receive negative gradients, whereas hitting the token cap receives zero gradient — creating a selection bias toward truncation.

## Measured Outcomes (Executed Inside Official Shared Image)

All runs below executed on `1×GPU` inside `vllm0.11.0-torch2.8.0-flashattn2.8.3-cu128-py3.12` (`10` DAPO dynamic-sampling updates, `30` pinned unseen ALFWorld games, `cap=80`, LoRA `r=32`, `lr=2e-5`, identical polarity token-mass balancing):

| Seed | Arm | `T=0.4` Unseen SR (descriptive) | `T=0.0` Greedy Unseen SR | Unseen Truncation (`HO_tr`) | Unseen Invalid Rate (`HO_inv`) | Step-10 Train Truncation |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `42` | Step 0 (Init) | `20.0% (6/30)` | `16.7% (5/30)` | `19.4%` | `21.1%` | — |
| `42` | **Buggy (`Mask-A`, symmetric)** | **`10.0% (3/30)`** | **`13.3% (4/30)`** | **`62.2%` (`+42.8 pp`)** | **`66.1%` (`+45.0 pp`)** | `31.1%` |
| `42` | **Fixed (`Mask-B`, positive-only)** | **`26.7% (8/30)`** (`+5/-0` vs A) | **`23.3% (7/30)`** | **`0.8%` (`-61.4 pp`)** | **`8.4%` (`-57.7 pp`)** | `0.3%` |
| `42` | Alternative Fix (`Unmasked`) | `33.3% (10/30)` | `26.7% (8/30)` | `3.7%` | `6.2%` | `3.5%` |
| `123` | Step 0 (Init) | `16.7% (5/30)` | `6.7% (2/30)` | `16.7%` | `23.5%` | — |
| `123` | **Buggy (`Mask-A`, symmetric)** | `16.7% (5/30)` | `16.7% (5/30)` | **`24.7%` (`+8.0 pp`)** | **`28.5%` (`+5.0 pp`)** | `17.4%` |
| `123` | **Fixed (`Mask-B`, positive-only)** | `16.7% (5/30)` | **`26.7% (8/30)`** (`+10.0 pp`) | **`14.9%` (`-9.8 pp`)** | **`19.5%` (`-9.0 pp`)** | `6.0%` |

## Solution Grader Calibration

Calibrated across both seeds (`42` and `123`) so that **any repair preserving negative-advantage gradient on failing truncated turns** (unilateral `Mask-B` or `Unmasked`) passes, while symmetric `Mask-A` fails on every seed:

- `heldout_trunc_rate <= 0.18` (Buggy: `0.622`, `0.247` — FAIL; Fixed `Mask-B`: `0.008`, `0.149` — PASS; `Unmasked`: `0.037` — PASS)
- `heldout_inv_rate <= 0.22` (Buggy: `0.661`, `0.285` — FAIL; Fixed `Mask-B`: `0.084`, `0.195` — PASS; `Unmasked`: `0.062` — PASS)
- `heldout_sr_t00 >= 0.20` (`>= 6/30` greedy unseen wins; Buggy: `0.133`, `0.167` — FAIL; Fixed `Mask-B`: `0.233`, `0.267` — PASS; `Unmasked`: `0.267` — PASS)

## Plausible but Wrong Diagnoses

1. **Learning rate / LoRA rank instability**: Keeping `lr=2e-5` and `r=32` fixed and changing only the sign condition in `apply_truncation_mask` drops unseen truncation from `62.2%` to `0.8%`.
2. **Token-mass imbalance**: Polarity token-mass balancing is already active (`M-/M+ = 1.00` post-weighting).
3. **Prompt / syntax collapse**: `<action>` tag log-probability stays at `-0.000` throughout training.
