"""Screen a fixed-output proposal under unchanged, non-overlapping wall times."""

import argparse
import json
import math


def budget(wall, target_pct, eligible=None, overhead=0.0):
    """All times in seconds. A missing upper bound cannot rule a route in or out."""
    values = (wall, target_pct, overhead) + (() if eligible is None else (eligible,))
    if not all(math.isfinite(x) for x in values):
        raise ValueError("all inputs must be finite")
    if wall <= 0 or target_pct <= 0 or overhead < 0:
        raise ValueError("wall and target must be positive, overhead nonnegative")
    needed = wall * (target_pct / (100.0 + target_pct))
    result = dict(wall_s=wall, target_pct=target_pct, eligible_s=eligible,
                  overhead_floor_s=overhead, required_net_saving_s=needed)
    if eligible is None:
        return dict(result, action="measure_coverage", upper_gain_pct=None)
    if not 0 <= eligible <= wall:
        raise ValueError("eligible must be a non-overlapping subset of wall")

    remaining = wall - eligible + overhead
    upper = 100.0 * ((eligible - overhead) / remaining) if remaining else None
    # Compare before rounding. Zero remaining time gives no finite upper bound.
    enough = eligible - overhead >= needed or math.isclose(
        eligible - overhead, needed, rel_tol=1e-12
    )
    return dict(result, upper_gain_pct=upper, unbounded=remaining == 0,
                action="test_hypothesis" if enough else "redirect_standalone")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wall", type=float, required=True, help="baseline seconds")
    parser.add_argument("--target-pct", type=float, required=True, help="e.g. 15 for +15%%")
    parser.add_argument("--eligible", type=float, help="upper bound on removable seconds")
    parser.add_argument("--overhead", type=float, default=0.0,
                        help="lower bound on added non-overlapping seconds")
    args = parser.parse_args()
    try:
        result = budget(**vars(args))
        print(json.dumps(result, allow_nan=False, sort_keys=True))
    except ValueError as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
