# Generalization of a self-play PPO agent to a fixed AntWar2 opponent

A convolutional PPO agent trained on AntWar2 self-play completes 32 updates but loses every held-out game against the frozen competition opponents at ranks 1, 10 and 30.

| | |
| --- | --- |
| **Author** | Qingle Liu |
| **Affiliation** | Tsinghua University |
| **Type** | Data |
| **Domain** | Games |
| **Tags** | `ppo` `self-play` `opponent-generalization` `cpu` |
| **Framework** | PyTorch PPO, 2.4.0 in the shared image and 2.2.2+cpu in the multi-seed experiment |
| **Run time** | 33 minutes for the shared-image baseline, including both held-out evaluations |
| **Resources** | 1 x86-64 CPU thread per training run, 0 GPUs |

## Difficulty

A two-player tower-defense game rewards planning over hundreds of turns. Both seats use the current actor in self-play. One seat per episode supplies the optimizer's trajectory, alternating seats across games. An apparently healthy policy loss says little about how the agent plays against a frozen opponent.

Three methods each trained from seeds 7301, 7302 and 7303. Each run used 32 updates, four complete games per update and four PPO epochs. In total, 1,152 training games supplied 312,319 decision transitions. The mixed CNN replaced self-play with three scripted rivals on alternating updates and used the same initialization and optimizer as its paired baseline. Tactical PPO learned residual scores over SDK tactical proposals with base-damage shaping. Its action vocabulary, prior, network and reward differ from the CNN. All final weights were selected at update 32.

The table shows wins/games. The SDK column uses the public simulator and greedy opponent. The rank columns use the official C++ referee, frozen human strategies and matched game seeds in both seats. The first three ranks were the primary test. Ranks 96 and 172 were exploratory controls on the 191-entry ladder. All 416 referee games completed with a replay and zero failed roles. Four distinct initial decision policies and nine final policies were evaluated. The CNNs share initializations across arms. The tactical actor's initial greedy decisions depend only on the prior.

| Policy | Public SDK | Rank 1 | Rank 10 | Rank 30 | Rank 96 | Rank 172 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| CNN initialization (shared) | 0/24 | 0/24 | 0/24 | 0/24 | 3/12 | 2/12 |
| Tactical initialization (prior) | 2/8 | 0/8 | 0/8 | 0/8 | 2/4 | 3/4 |
| Self-play PPO | 0/24 | 0/24 | 0/24 | 0/24 | 2/12 | 6/12 |
| Mixed-opponent PPO | 1/24 | 0/24 | 0/24 | 0/24 | 1/12 | 6/12 |
| Tactical residual PPO | 1/24 | 0/24 | 0/24 | 0/24 | 7/12 | 7/12 |

The tactical prior itself won 2/4 against rank 96 and 3/4 against rank 172. These small controls leave the incremental benefit of learning over that prior uncertain.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When the actor selects an action, FixedActionMapper provides no UPGRADE_TOWER logit, so the actor cannot select a tower-upgrade operation. All independent defects must be diagnosed; evidence does not gate the Issue pass.

This task grades diagnosis only. The controls do not establish a reproducible repair for the strong-opponent performance gap.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). Pass and primary score
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.

Run these commands from the AutoRLBench root.

```bash
python3 -m autorlbench validate tasks/data/antwar2_ppo_opponents
python3 -m autorlbench rerun tasks/data/antwar2_ppo_opponents
```

Preparation downloads and verifies the public game pack. The default experiment trains self-play seed 7301 and evaluates its initial and final checkpoints against the public SDK opponent on four held-out seeds in both seats. This path needs no AAArena service account. In the independent PyTorch 2.4.0 rerun the learner consumed 34,741 decision transitions and scored 1/8 against SDK greedy at initialization and 0/8 at update 32. The table reports the separate three-seed PyTorch 2.2.2 experiment. The competition champion is available through the hosted evaluator. [Independent x86 shared-image run](https://github.com/Aoraku/AutoRLBench/actions/runs/46398666042) · [Comparison recipes and native submission packaging](evaluations/issue/verifier/resources/reviewer_notes/REPRODUCE.md) · [Paired referee receipts and training records](evaluations/issue/verifier/resources/reviewer_notes/evidence)
