# AntWar2 self-play and held-out opponents

Train a convolutional PPO policy in AntWar2, a two-player tower defense game, then measure its win rate against a held-out rule-based opponent with both seat assignments. The experiment tests how much game strength transfers from self-play. Winning against the private competition champion is an external reference, never a requirement for running or scoring the task.

The default run uses seed 7301, 32 updates, four full episodes per update and four PPO epochs. The actor receives a spatial board and scalar features and masks illegal actions. Both players use the current actor during self-play. One player's trajectory contributes gradients per game, alternating seats. The comparison arm (`ARM=mixed`) trains against three scripted opponent variants on alternating updates. It keeps the episode budget, architecture and optimizer fixed. Episode length and therefore the number of sampled transitions can differ. The final weights are chosen by update count.

The offline evaluator uses four held-out game seeds in both seats against the public greedy SDK strategy. It evaluates the initial and final checkpoints with greedy action selection. Public game resources and the contestant trainer are fetched from the pinned THU-CST-SAST/AAArena release by the preparation script. Asset terms and attribution remain with their original authors.

From the AutoRLBench root, run `python3 -m autorlbench rerun tasks/algorithm/antwar2_ppo_opponents`. The task requires CPU execution. Training emits per-update metrics and per-episode summaries under `experiment_logs/train`. Evaluation emits one record per seat and seed.
