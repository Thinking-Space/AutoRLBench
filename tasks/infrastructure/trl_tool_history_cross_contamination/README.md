# Python repair continuations use another rollout's history

Qwen3-4B is trained with GRPO on real Python repairs; the vLLM server continues 338 of 844 post-tool samples from a different history than the receiving rollout.

| | |
| --- | --- |
| **Author** | Purva Chiniya |
| **Affiliation** | Independent Researcher |
| **Type** | Infrastructure |
| **Domain** | Code |
| **Tags** | `continuation-mismatch` `history-subsampling` `cross-rollout-contamination` |
| **Framework** | TRL (GRPO) |
| **Run time** | ~8 minutes per run |
| **Resources** | 2 GPU |

## Difficulty

`GRPOTrainer._generate_single_turn` reuses four generations after tool use. `VLLMGeneration.generate` consequently takes every fourth input history and draws four outputs from each retained history. The optimization is valid for initial shared prompts but invalid after independently executed tools. Shapes remain valid and the model sometimes repairs bugs: development success is 4/16 trajectories, or 1/4 bugs, at steps 0–3 in both arms. The short run does **not** establish a repair-success improvement or generalization gain.

Across training and development evaluation, the defective run has 338/844 continuation mismatches, versus 0/832 after the upstream fix. Initial inputs have 0/160 mismatches in each arm. Among rows in naturally divergent continuation groups, the counts are 337/615 versus 0/357. The actual server's echoed prompt token IDs match the submitted client IDs throughout. Replaying captured natural histories through both production dispatch functions gives 1/4 versus 0/4 mismatches; identical-history and initial-generation controls both give 0/4. Full request and tool evidence is retained because correspondence, rather than reward alone, establishes the failure.

## Reference solution

The diagnosis below explains the fault. The current required entities and minimal
mechanisms are defined in [ground_truth.json](evaluations/issue/ground_truth.json);
evidence detail and repair suggestions do not add pass conditions.

- **issue**: Verdict `unhealthy`. When _generate_single_turn dispatches post-tool continuations, it retains self.num_generations as the requested multiplicity instead of requesting one continuation for each existing trajectory history. When VLLMGeneration.generate receives those post-tool rows, all_prompts[::num_generations] subsamples distinct histories and n=num_generations expands the retained prompts, causing returned continuations to be assigned to rows with different histories. Independent defects are scored separately in `defect_recall`; evidence does not gate `core_pass`.

The cases are original BugsInPy defects, with unchanged regression/non-regression tests from pinned reference revisions. All 28 defective cases fail and all 28 reference repairs pass on Linux. Related source files share a split. Eight sealed cases were admission-tested on CPU but never evaluated with the policy. Tool calls are capped at six; tests run on fresh copies with fixed commands, collection-count checks, and resource limits. This controlled tool interface is not an OS security sandbox. Public-case familiarity and the small development set limit conclusions.

## Verification

- **issue**: the shared structured evaluator reads `agent_answer.md` against
  [ground_truth.json](evaluations/issue/ground_truth.json). `score` and `passed`
  use `core_pass`: correct verdict, all required defect entities and mechanisms,
  and no endorsed contradictory claim. C uses 3 votes; B/D use 1. Evidence is
  non-blocking; `strict_pass`, `defect_recall` and `tiered_score` remain diagnostic.
  The original [oracle.md](evaluations/issue/oracle.md) remains the human reference.
