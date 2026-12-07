# Reference repair

Apply `reference.patch` from the workspace root. Qwen3 constructs its rotary inverse frequencies in FP32. Restricting the reference model’s BF16 conversion to its parameters preserves those frequencies for FSDP scoring. Loading the reference model at the original precision is another admissible repair.

The verifier independently scores every generated action and reconstructs the declared GRPO objective. Alternative implementations receive the same credit when their measured four-step trajectory satisfies the objective checks. `calibration.json` contains all four updates from the ordinary training pair and the separate pair that recorded worker state.
