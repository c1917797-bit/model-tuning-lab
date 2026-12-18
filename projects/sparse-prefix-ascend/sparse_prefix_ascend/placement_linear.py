"""Exact block-binned sparse prefix placement with a monotone upper hull."""

from __future__ import annotations

from collections import deque


def solve(
    depths: list[int],
    max_depth: int = 16384,
    step: int = 128,
    slots: int = 2,
    minimum: int = 1024,
) -> tuple[int, ...]:
    """Maximize total reusable tokens for equally weighted overlap depths.

    A request recovers the deepest chosen checkpoint no later than its overlap.
    Clamp observations to [0, max_depth] and round down to whole blocks.
    Checkpoints must be positive multiples of step and at least minimum.

    For D observations, N blocks and K occupied eligible bins, histogram and
    placement take O(D + N + K * min(slots, K)) time. Backtracking uses one
    index per bin per DP row. No probabilities or floating point are used.
    """
    if any(type(x) is not int for x in (max_depth, step, slots, minimum)):
        raise TypeError("placement parameters must be integers")
    if step <= 0 or min(max_depth, slots, minimum) < 0:
        raise ValueError("step must be positive; limits must be non-negative")
    if any(type(depth) is not int for depth in depths):
        raise TypeError("overlap depths must be integers")

    first = max(1, (minimum + step - 1) // step)
    last = min(max_depth, max(depths, default=0)) // step
    if slots == 0 or last < first:
        return ()
    weights = [0] * (last - first + 1)
    for depth in depths:
        block = min(depth // step, last)
        if block >= first:
            weights[block - first] += 1

    # Moving an unused-bin checkpoint to its next occupied bin cannot hurt.
    # An unserved checkpoint can be dropped entirely.
    positions = []
    counts = [0]
    for block, weight in enumerate(weights, first):
        if weight:
            positions.append(block * step)
            counts.append(counts[-1] + weight)
    n = len(positions)
    if slots >= n:
        return tuple(positions)

    # F[k,j] = max_{0 <= i < j} F[k-1,i] + positions[i]*(counts[j]-counts[i]).
    # i indexes the last checkpoint. The first i bins use the earlier plan.
    # Each candidate gives a line (slope, intercept, i), evaluated at counts[j].
    previous = [0] * (n + 1)
    parents = []
    for _ in range(slots):
        hull: deque[tuple[int, int, int]] = deque()
        current = [0] * (n + 1)
        parent = [0] * (n + 1)
        for i, slope in enumerate(positions):
            intercept = previous[i] - slope * counts[i]
            # Slopes strictly increase. Remove the middle line if its left
            # intersection is no earlier than its right one, by cross-product.
            while len(hull) >= 2:
                m0, b0, _idx0 = hull[-2]
                m1, b1, _idx1 = hull[-1]
                if (b0 - b1) * (slope - m1) < (b1 - intercept) * (m1 - m0):
                    break
                hull.pop()
            hull.append((slope, intercept, i))

            # Queries also increase. Each line enters once and exits at most
            # once per row. Prefer the larger slope on an exact tie.
            x = counts[i + 1]
            while len(hull) >= 2:
                m0, b0, _idx0 = hull[0]
                m1, b1, _idx1 = hull[1]
                if m0 * x + b0 > m1 * x + b1:
                    break
                hull.popleft()
            m, b, parent[i + 1] = hull[0]
            current[i + 1] = m * x + b
        parents.append(parent)
        previous = current

    chosen = []
    end = n
    for parent in reversed(parents):
        if not end:
            break
        end = parent[end]
        chosen.append(positions[end])
    return tuple(reversed(chosen))
