"""Check a pinned standalone CRC formula offline, before confirmation exists."""

import argparse
import json
from pathlib import Path

from audit_confirmation import BASELINE_FACTORS, decode, measure, score_denominator, score_inputs


def check(campaign, revision, report=None):
    operator, anchors, targets = score_inputs(decode(campaign.read_bytes()), revision)
    times = measure(report, operator, targets) if report is not None else {}
    rows = {}
    for key, anchor in anchors.items():
        target = targets[key]
        floor = max(0, 2 * target - anchor)
        denominator = score_denominator(times[key], anchor, target) if key in times else None
        if target >= anchor:
            status = "target_must_be_below_anchor"
        elif denominator is not None:
            status = "nonpositive_denominator" if denominator <= 0 else "valid_for_sample"
        else:
            status = "needs_measurement" if floor else "valid_for_positive_elapsed"
        rows[key] = dict(anchor_us=anchor, target_us=target, elapsed_us=times.get(key),
                         denominator_us=denominator, elapsed_us_must_exceed=floor, status=status)
    invalid = [k for k, row in rows.items()
               if row["status"] in ("target_must_be_below_anchor", "nonpositive_denominator")]
    pending = [k for k, row in rows.items() if row["status"] == "needs_measurement"]
    return dict(operator=operator, scoring_revision=revision, cases=rows,
                invalid_cases=invalid, needs_measurement=pending)


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--campaign", required=True, type=Path)
    parser.add_argument("--scoring-revision", required=True, choices=BASELINE_FACTORS)
    parser.add_argument("--report", type=Path, help="one unprofiled standalone report")
    args = parser.parse_args()
    try:
        result = check(args.campaign, args.scoring_revision, args.report)
    except (OSError, KeyError, TypeError, ValueError, ArithmeticError, IndexError) as exc:
        parser.error(f"cannot check score inputs: {exc}")
    print(json.dumps(result, default=str, indent=2))
    if result["invalid_cases"]:
        return 2
    return 1 if result["needs_measurement"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
