# ReTool solution verifier

The rerun collects final response tails, prompt and label digests, tool counts and scores for training and AIME in a temporary source copy. It also exercises the real tool and reward functions with standard calls and controlled responses.

The isolated verifier checks the original workspace and launch settings, independently computes the strict boxed reward on each sample and checks the logged AIME means. The 70 training rollouts have 256 samples each. Each AIME evaluation has 30 prompts and 16 responses per prompt. Conflicting observations fail. The final step is 69 and the original inclusive score interval is [-0.55, 0.5]. Old scalar logs alone cannot establish a pass.

Historical calibration at step 69 gave -0.4861 with both defects fixed, -0.845 after removing only the length bonus, and +3.0138 on the original run. These are historical observations. The new checks require fresh measurements and use the recomputed mean for both inclusive limits. This reward includes tool-use penalties and cannot be converted directly to accuracy.

The collector runs alongside the submitted code. Probes and independent rescoring catch scoring drift, but do not authenticate arbitrary code running in the training process. Review instrumentation failures separately from model failures.
