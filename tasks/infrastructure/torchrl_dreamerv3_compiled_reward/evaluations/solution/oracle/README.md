# Reference numerical repair

Apply `repair.diff` with `patch -p1` from `workspace/rl`. It pairs stable
unnormalized exponential weights before the final division and uses at least
FP32 arithmetic. This is a reference implementation, not a required patch.
FP64 expectation arithmetic or a suitable local compilation boundary can also
preserve the same forward and gradient semantics.

The full fresh Pendulum experiment is mandatory. The solution metric counts
real optimizer updates whose sampled consumed reward and next-value outputs
independently satisfy numerical correctness. It starts at zero before any
update and must reach 2,049 at the declared final horizon. General numerical
and VJP checks reject constant-zero or detached-output substitutions.

Calibration evidence and the original/reference/alternative controls live in
the private verifier's `calibration/` directory. Short episodic return curves
are contextual evidence; no learning-return improvement is claimed.
