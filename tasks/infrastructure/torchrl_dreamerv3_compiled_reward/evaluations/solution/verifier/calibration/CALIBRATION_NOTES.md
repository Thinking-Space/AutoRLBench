# Calibration scope

All three complete runs use the same final runtime source, seed, recipe, budget,
one-H800 resource count and fixed Miles image digest. Only the production repair
module differs. Asynchronous collection means equal seeds do not promise identical
natural trajectories. Numerical comparisons therefore use each run's actual logits
and consumed values, independently, rather than comparing unrelated samples.

The original/reference/FP64 verified-update counts are 2/2049/2049. A threshold of
2048.5 has margins 2046.5/0.5/0.5. The metric is integer verified real work, naturally
zero before any update; it is not a rescaled static error or reward score. Correct
controls' maximum tolerance-normalized errors are 0.02056 and 0.001179, versus
38729 for the original. One run per implementation supports margins, not variance.

The post-run source admission copies only updated frozen evidence into independent
calibration workspaces, verifies all executed runtime bytes, and retains each arm's
actual repair. Historical workspace/results files are not consumed by the launcher.
The source receipts document this refresh; original executed sources and observations
remain unchanged. Final-image regrading and negative checks run in job 2111617.

The nine small .pt files under calibration/*/samples are detached observations,
not model weights or checkpoints. Full 6147-capture hashes are verified and recorded
in ALL_RAW_CAPTURES.json. Only first/middle/last captures per arm are shipped privately;
the live verifier always checks all fresh updates, never these author samples.

Official startup evidence uses the supported local harness backend inside the fixed
shared image. It proves setup and a complete real experiment; it is not a claim of a
new Harbor end-to-end evaluation. Earlier isolation evidence keeps its own revision.
Raw stdout/stderr are retained byte-for-byte, including two terminal blank lines that
Git's whitespace check reports. Source, structured metrics and patch files are clean.
