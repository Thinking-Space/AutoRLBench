# Judge service capacity and reward admission disagree in the first GRPO rollout

Training Qwen3-VL-4B-Thinking with GRPO on 768 CUA-Gym tasks starts two Judge replicas but registers one, then rejects 73 of 96 groups by comparing Judge rewards to independent environment scores, accepting only 7 of 32 required groups.

| | |
| --- | --- |
| **Author** | Zhizhou Wang |
| **Affiliation** | Southwest Jiaotong University |
| **Type** | Reward |
| **Domain** | CUA |
| **Tags** | `hard-candidate` `judge-reward` `router` `dapo` `multi-cause` |
| **Framework** | slime GRPO, Slime 0.3.0-based runtime |
| **Run time** | ~67 minutes |
| **Resources** | 16 × H100 (80 GB) |

## Difficulty

The service banner claims two workers, policy-router logs initially list none, and long Judge queues coexist with 49 trajectory timeouts. The agent must distinguish the two routers and trace reward provenance across generation and DAPO admission. Source was restored from recorded post-incident edits; the launcher and scheduler line numbers agree with the raw run. Both actual service logs and all 768 compact trajectory records are provided. A low acceptance rate cannot be attributed solely to task difficulty.


Empirical difficulty calibration (2026-11-12): stock dsh-tui with `deepseek-v4.1-flash-mb`, high reasoning, passed **0/2** final isolated attempts (weighted scores **0.266667 / 0.288889**; root/evidence pairs **0.0/0.333333** and **0.0/0.444444**). Both agents completed normally within the 1800-second budget, reported `input_unchanged=true`, and submitted diagnoses; neither result is a timeout or API failure. These two samples establish observed difficulty for this configuration, not universal frontier-model failure.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When the Judge replica startup loop appends the store-action --worker-urls option once per replica, the router parser retains only the last occurrence, so only http://host_0:31102 is registered instead of both Judge worker URLs. When Judge mode evaluates a trajectory, episode_rewards rejects it as inconsistent_reward whenever child.get_reward_value(args) is not exactly equal to child.metadata['gui_score'], even though the configured Judge reward and independent environment score are not required to match. In the reward-producing path, env_client.evaluate() first produces eval_score that finalization stores as sample.metadata['gui_score'], while the later _judge_reward(...) call independently assigns the Judge verdict to sample.reward['score'] without an alignment handoff between the two sources. All independent defects must be diagnosed; evidence does not gate the Issue pass.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `strict_pass`: correct verdict, all required defect entities and mechanisms,
  no endorsed contradictory claim, and no unrelated independent root-cause
  attribution (FP = 0). Pass rates use the same decision. Mechanism and negative checks use 3 votes;
  entity extraction and evidence use 1. Evidence is non-blocking; detailed diagnostics remain in JSON.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
