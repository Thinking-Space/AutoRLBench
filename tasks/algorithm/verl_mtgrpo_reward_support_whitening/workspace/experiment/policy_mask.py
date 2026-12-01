"""Select the token mask consumed by the public PPO policy-loss reduction.

Both input masks use the original response-token coordinates. Return a
rectangular plain Python bool matrix of the same shape.
SPDX-License-Identifier: Apache-2.0
"""


def select_policy_loss_mask(response_mask, support):
    if len(response_mask) != len(support) or any(len(a) != len(b) for a, b in zip(response_mask, support)):
        raise ValueError("policy mask inputs must align")
    return [[bool(value) for value in row] for row in response_mask]
