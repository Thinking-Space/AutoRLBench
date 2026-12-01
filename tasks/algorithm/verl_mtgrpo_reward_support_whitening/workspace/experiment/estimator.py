"""Final token-advantage estimation for the multi-channel training recipe.

Inputs are rectangular plain Python lists in response-token coordinates. The
caller already computed group-normalized weighted contributions and eligibility.
Return the arrays and scalar statistics consumed by the training bridge.
SPDX-License-Identifier: Apache-2.0
"""

import math


def estimate(composed, response_mask, support, epsilon=1e-8):
    if epsilon <= 0 or not math.isfinite(epsilon):
        raise ValueError("whitening epsilon must be finite and positive")
    width = len(composed[0]) if composed else 0
    if (len(response_mask) != len(composed) or len(support) != len(composed)
            or any(len(row) != width for rows in (composed, response_mask, support) for row in rows)):
        raise ValueError("estimator inputs must align in response-token coordinates")
    whitening_mask = [[bool(value) for value in row] for row in response_mask]
    selected = [float(composed[i][j]) for i in range(len(composed))
                for j in range(width) if whitening_mask[i][j]]
    count = len(selected)
    mean = math.fsum(selected) / count if count else 0.0
    variance = math.fsum((value - mean) ** 2 for value in selected) / (count - 1) if count > 1 else 0.0
    scale = 1.0 / math.sqrt(variance + epsilon)
    advantages = [[(float(composed[i][j]) - mean) * scale if whitening_mask[i][j] else 0.0
                   for j in range(width)] for i in range(len(composed))]
    return {"advantages": advantages, "whitening_mask": whitening_mask,
            "whitening_count": count, "whitening_mean": mean,
            "whitening_variance": variance}
