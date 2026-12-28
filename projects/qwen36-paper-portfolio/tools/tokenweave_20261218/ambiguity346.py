"""Diagnostic only: withhold conflicting first and final options from S339.

Re-read the original 0.2.0 responses through S339 and pair186.describe. A
conflict means different option letters, even when both letters are wrong.
Do not infer conflicts from correctness bits. Identical text and finish on
the same input keep the same grade. Gross losses never receive win credit.
"""
from collections import Counter
import json
from pathlib import Path
import sys
from unittest.mock import patch

import pair186
import sensitivity339
from q64_audit import check
from roll187 import STAGES


def inspect(left, right):
    counts = Counter()
    for a, b in zip(left, right, strict=True):
        check((a["ordinal"], a["request"]) == (b["ordinal"], b["request"]), "input")
        counts["rows"] += 1
        for arm, x in zip("AB", (a, b), strict=True):
            conflict = x["first"] is not None and x["final"] is not None and x["first"] != x["final"]
            check(x["conflict"] is conflict and (x["final"] is None) == (x["last"] is None),
                  "option conflict")
            counts[arm + "_conflicts"] += int(conflict)
            counts[arm + "_both_wrong"] += int(conflict and not x["correct"] and not x["last"])
            counts[arm + "_last_correct"] += int(x["last"] is True)
            counts[arm + "_confirmed"] += int(x["last"] is True and not conflict)
        if (a["text"], a["finish"]) == (b["text"], b["finish"]):
            check(all(a[x] == b[x] for x in ("first", "final", "correct", "last")), "identical")
            continue
        counts["changed_conflict_pairs"] += int(a["conflict"] or b["conflict"])
        # Preserve S339's extra caution: an unresolved pair counts even
        # when only B lacks an option and A has an explicit wrong answer.
        for mode in ("original", "score_disagreement", "withheld"):
            def grade(x):
                if x["conflict"] and (mode == "withheld" or
                                      (mode == "score_disagreement" and x["correct"] != x["last"])):
                    return None
                return x["last"]
            u, v = grade(a), grade(b)
            counts[mode] += int(v is not True and not (u is False and v is False))
    return counts


def report(total, old):
    n = total["A_confirmed"]
    upper = total["withheld"]
    check(total["rows"] == old["count"] and
          [total[a + "_last_correct"] for a in "AB"] == old["last_correct"] and
          total["original"] == old["last_observed_losses"] + old["further_possible_losses"],
          "S339 totals")
    check(n > 0 and total["original"] <= total["score_disagreement"] <= upper <= total["rows"],
          "sensitivity")
    return dict(count=total["rows"], conflicts=[total[a + "_conflicts"] for a in "AB"],
                both_wrong_conflicts=[total[a + "_both_wrong"] for a in "AB"],
                changed_conflict_pairs=total["changed_conflict_pairs"],
                previous_upper=total["original"], upper=upper,
                extra_from_both_wrong=upper-total["score_disagreement"],
                confirmed_correct=[total[a + "_confirmed"] for a in "AB"],
                gross_upper_pct=100*upper/n, gross_upper_below_one_percent=100*upper < n)


def audit(job):
    extract = pair186._extract
    waiting = {}
    groups = {}

    def record(j, part, k, i, arm, score, stage):
        rows = extract(j, part, k, i, arm, score, stage)
        # S200 first verifies legacy pairs. Only the subsequent supplement
        # has the same frozen A and the deployed 0.2.0 B.
        key = (k, i)
        if arm == "A":
            check(key not in waiting and key not in groups, "duplicate native")
            waiting[key] = rows
        else:
            check(arm == "B" and key in waiting, "native pair")
            native = waiting.pop(key)
            if stage != 170:
                check(score["wheel"] == pair186.WHEEL and key not in groups, "wheel")
                groups[key] = inspect(native, rows)
        return rows

    with patch.object(pair186, "_extract", record):
        old = sensitivity339.audit(job)
    check(not waiting and set(groups) == {(k, i) for k in (32, 64) for i in STAGES}, "coverage")
    profiles = {}
    for k in (32, 64):
        total = Counter()
        for i in STAGES:
            total.update(groups[k, i])
        profiles[str(k)] = report(total, old["profiles"][str(k)])
    return dict(profiles=profiles, original_review=old["original_review"], diagnostic_only=True,
                frozen_scoring_changed=False, free_token_lossless=False)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), sort_keys=True, allow_nan=False))
