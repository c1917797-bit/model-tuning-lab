"""Sign-flip sensitivity counts for a verified CPU panel, never a release gate.

The eight positions share a flip in each block. The coarser check shares it
across a whole four-block square. Even its smallest tail is 1/16, above 5%.
"""

import numpy as np

from switch_step_noise import STEPS, _blocks
from switch_trial import require

BLOCK_MASKS = 1 << 16
SQUARE_MASKS = 1 << 4


def _flips(vectors):
    # Keep both copies for zero vectors: assignments, not distinct scores,
    # define the denominator. All partial sums are between -16 and 16.
    scores = np.zeros((1, len(STEPS)), dtype=np.int8)
    for vector in vectors:
        scores = np.concatenate((scores + vector, scores - vector))
    return scores


def _max_tail(scores, observed):
    return np.count_nonzero(scores.max(axis=1, keepdims=True) >= observed, axis=0)


def audit(rows, reference, arms):
    """Return inclusive one-sided tail counts. A positive score indicates more slow blocks."""
    require(
        (
            reference == "native"
            and arms in (("repeat",), ("patched",), ("placebo",), ("patched", "placebo"))
        )
        or (reference == "patched" and arms == ("placebo",)),
        "unexpected sign contrast",
    )
    blocks = sorted(_blocks(rows), key=lambda r: (r["worker"], r["block"]))
    signs = np.empty((len(blocks), len(STEPS)), dtype=np.int8)
    for i, row in enumerate(blocks):
        t = row["times"]
        for j, key in enumerate(STEPS):
            # Compare before casting. This also preserves a half-nanosecond
            # difference between the paired repeat mean and its control.
            diff = sum(t[arm][key] for arm in arms) - len(arms) * t[reference][key]
            signs[i, j] = (diff > 0) - (diff < 0)

    observed = signs.sum(axis=0)
    scores = _flips(signs)
    raw = np.count_nonzero(scores >= observed, axis=0)
    adjusted = _max_tail(scores, observed)
    # Validated worker-major ordering keeps worker × block//4 contiguous.
    squares = signs.reshape(4, 4, len(STEPS)).sum(axis=1, dtype=np.int8)
    clustered = _max_tail(_flips(squares), observed)
    return {
        key: dict(
            score=int(observed[j]),
            block_tail=int(raw[j]),
            block_max_tail=int(adjusted[j]),
            square_max_tail=int(clustered[j]),
        )
        for j, key in enumerate(STEPS)
    }
