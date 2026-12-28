"""Sensitivity of the existing last-line diagnostic to non-parsed completions.

Run on yyp against the original 0.2.0 data. The frozen score is never
replaced. The bound assumes identical responses keep identical grades and
an explicit, parseable final letter is graded by the existing answer key.
"""
import json
from hashlib import sha256
from pathlib import Path
import sys
from unittest.mock import patch

import review200 as source
from q64_audit import check

PIN = "a41fd92f53ae61d8319255500497a0d25bc0eee3ff22b9ace07c1a17fb81d3be"
ISSUES = {"explicit_loss", "explicit_gain", "both_wrong", "correct_to_length",
          "correct_to_unparsed", "unparsed_to_correct", "both_length", "unresolved"}


def bound(parts, summary):
    n = summary["count"]
    base, candidate = summary["diagnostic"]["correct"]
    raw = summary["diagnostic_ordinals"]
    check(set(raw) <= ISSUES and base > 0, "group or denominator")
    ids = [i for values in raw.values() for i in values]
    check(len(ids) == len(set(ids)) and n == sum(
        p["groups"].get("unchanged_response", 0) + p["groups"].get("changed_same_explicit", 0)
        for p in parts) + len(ids), "pair accounting")
    counts = {key: len(raw.get(key, [])) for key in sorted(ISSUES)}
    parsed = [sum(p[arm]["explicit_final"] for p in parts) for arm in ("native", "candidate")]
    check(all(0 <= correct <= coverage <= n for correct, coverage in
              zip((base, candidate), parsed, strict=True)), "coverage")
    observed = sum(counts[k] for k in ("explicit_loss", "correct_to_length", "correct_to_unparsed"))
    unknown = counts["unresolved"] + counts["both_length"]
    check(len(summary["diagnostic"]["lost"]) == observed and base - observed +
          counts["explicit_gain"] + counts["unparsed_to_correct"] == candidate, "historical grades")
    # Count every unresolved, changed pair as one further possible loss.
    # An unparsed native -> correct candidate cannot be a regression.
    # Even ignore explicit wins. The native denominator is at least base.
    return dict(count=n, last_parsed=parsed, last_correct=[base, candidate], groups=counts,
                last_observed_losses=observed, further_possible_losses=unknown,
                gross_upper_pct=100*(observed+unknown)/base,
                gross_upper_below_one_percent=100*(observed+unknown)<base,
                changed_both_first_missing=summary["changed_both_first_missing"])


def audit(job):
    actual = source.summarize
    rows = {}

    def record(parts):
        row = actual(parts)
        k = str(parts[0]["profile"])
        check(k not in rows and row["version"] == "0.2.0", "version or duplicate")
        rows[k] = bound(parts, row)
        return row

    with patch.object(source, "summarize", record):
        review = source.finish(job)
    digest = sha256((json.dumps(review, sort_keys=True, allow_nan=False)+"\n").encode()).hexdigest()
    check(set(rows) == {"32", "64"} and digest == PIN, "original 76 pairs")
    return dict(profiles=rows, original_review=digest, diagnostic_only=True,
                frozen_scoring_changed=False, free_token_lossless=False)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
