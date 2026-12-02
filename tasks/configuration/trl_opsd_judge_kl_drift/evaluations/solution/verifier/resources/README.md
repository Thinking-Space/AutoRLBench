# Scoring resources

The entrypoint is `../test.sh`. `grader_spec.json` fixes the source/data hashes,
configuration, probe identities and final-step scoring contract. Only files
under `$AUTORLBENCH_RESULTS/experiment_logs` from the fresh harness run count.

- Metric: `kl_reduction_from_initial`, recomputed from probe row statistics.
- Final step: 7; mode: final; minimum score: 0.0002; initialization score: 0.
- Expected probes: 0, 5, 7; seven real updates, eight examples per update.
- No reference reward, accuracy or learning-rate component contributes to score.

Resources are private verifier inputs, never writable or visible to the agent.
