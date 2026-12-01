# Independent artifact checks

These checks read the final actor and critic checkpoint from the same completed training run documented in the parent directory. They ran in a separate process using the pinned official image, Torch 2.13.0+cu129 and one H800 GPU for generation. Each stage's command, exit status and stdout/stderr are retained. `source_identity.json` links the checks to the original runtime record and checkpoint metadata hashes.

`basic.json` checks the training exit, saved checkpoint inventory, storage references and optimizer counters. `actor_content.json` reads all model tensor groups using PyTorch DCP and the pinned Miles Qwen conversion code. Its 399 named tensors include the duplicated tied output embedding. `initial_comparison.json` verifies the complete converted key/shape/dtype set against the pinned initial HF model. `critic_content.json` reads every native critic model tensor; optimizer and non-tensor extra state are outside that content check.

`functional.json` records an independent Transformers load of the exported final actor with no missing, unexpected or mismatched keys, followed by greedy generation on the first four natural GSM8K test questions. It retains exact prompts, reference answers, generated text/token IDs, logit statistics and generation settings. This is a four-prompt functional probe; it does not estimate benchmark accuracy, learning gains or optimizer resume correctness. No live actor capture was taken during the original training run.

Raw checkpoint shards and the generated `actor_hf` directory are not shipped. Paths to those files describe artifacts that a rerun regenerates; they are linked by content hashes in the reports. Hash fields preserve the original source bytes, so they need not match a report whose private paths have been relocated. The author manifest records original and packaged hashes separately. The earlier `../checkpoint_observations.json` used a separate CPU environment and only sampled small tensors; it is retained with that original scope.

After preparing assets and completing a new three-rollout training run, the portable replay entry is:

```bash
/opt/sglang/bin/python3 replay_artifact_checks.py \
  --run-dir <completed-ppo-run> --out-dir <new-artifact-check-directory>
```

The replay requires the pinned official runtime and a GPU. It writes a new approximately 9 GB HF export plus logs, and it refuses to overwrite its output directory. Four of its five inspection scripts are byte-identical to the recorded job's scripts; the basic completion script only removes private default paths and neutralizes scope wording. The relocated replay wrapper has passed syntax checks; its execution is still pending.
