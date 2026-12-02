# Inconsistent critic target units in AntWar2 PPO

The AntWar2 PPO critic regresses on batch-standardized returns, while its advantage estimator consumes the critic's predictions as raw discounted game rewards.

| | |
| --- | --- |
| **Author** | Qingle Liu |
| **Affiliation** | Tsinghua University |
| **Type** | Algorithm |
| **Domain** | Games |
| **Tags** | `ppo` `self-play` `value-estimation` `cpu` |
| **Framework** | PyTorch 2.4.0 (shared image), PPO |
| **Run time** | Approximately 1 minutes for four updates and paired held-out evaluation |
| **Resources** | 1 x86-64 CPU thread, 0 GPUs |

## Difficulty

A healthy-looking loss masks a unit mismatch over hundreds of AntWar2 turns. The critic and policy share a network. On a terminal transition the value bootstrap vanishes, so the regression target in GAE reward units is known exactly, including the dense reward on that turn. In a replay of the first historical update, a reward of −1.5074 became a target of −4.9839 and a reward of +1.5156 became +3.9611. All 1,093 samples and the logged optimization metrics came from the original self-play recipe. The issue concerns the learning signal; the experiment does not attribute any particular match loss to it.

## Reference solution

- **issue**. Trace the shaped rewards through GAE, minibatch preparation, value regression and subsequent rollouts. The default standardizes just the critic training targets, per batch. The rollout value predictions enter raw-reward GAE without any inverse transform. Advantage standardization for the actor is independent.
- **solution**. Preserve raw reward units for the value targets by disabling return standardization. Keep the optimizer, rollout length, advantage normalization, reward scale and environment fixed.

## Verification

- **issue**. The upstream diagnosis verifier grades the explanation against the hidden oracle.
- **solution**. At update 4 the mean absolute discrepancy between the critic regression target and the final reward must be at most 0.00001 over four terminal observations from two held-out games. The grader cross-checks the scalar against the per-seat records, training sample counts, opposite-signed rewards and launcher hashes. This tolerance accommodates float32 roundoff.

| Seed | Default target error | Repaired target error |
| ---: | ---: | ---: |
| 7301 | 0.462434 | 2.99e-8 |
| 7302 | 0.307262 | 3.09e-8 |
| 7303 | 1.613109 | 2.14e-8 |

The table uses six paired CPU runs in PyTorch 2.2.2. The two conditions for each seed have identical terminal rewards before the first gradient update. Later evaluation uses the same held-out game seeds and each run's own current policy. The learned value prediction itself had mixed results at update 4: final-reward prediction MAE decreased in one of three paired seeds. Correcting the label units alone does not guarantee better game play. [Per-update records and reference repair](evaluations/solution/oracle)

From the AutoRLBench root:

```bash
python3 -m autorlbench validate tasks/algorithm/antwar2_critic_units
python3 -m autorlbench rerun tasks/algorithm/antwar2_critic_units
```

The upstream Docker rerun completed all four updates in both conditions. At update 4 the default target error was 0.806442 and the repair yielded 2.34e-08. The solution verifier rejected the default and accepted the repair. [Shared-image runs and artifacts](https://github.com/Aoraku/AutoRLBench/actions/runs/46796713963)
