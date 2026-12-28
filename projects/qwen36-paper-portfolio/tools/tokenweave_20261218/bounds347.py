"""Paired sensitivity bounds, keeping the S337 frozen results separate.

A known grade is derived from the existing explicit final-line option only
when there is no conflicting first-line letter. All else is unknown. A and
B with identical answer text and stop status share their grade on that item.
Export counts only. There is no new grading, prediction or sample selection.
"""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import ambiguity346 as base
from q64_audit import check

PIN = "0e540ad9c07031e14481b5e5ef15ca3150e37c9b0c4f33c29a9cb991d87dbfbd"


def bounds(table):
    # T means known correct, F known wrong, U unknown. '=' imposes a
    # single grade for identical responses, '!' permits separate grades.
    allowed = {"="+s+s for s in "TFU"} | {"!"+a+b for a in "TFU" for b in "TFU"}
    check(set(table) <= allowed and all(type(v) is int and v >= 0 for v in table.values()), "cell")
    d = Counter(table)
    a = sum(v for s,v in d.items() if s[1] == "T")
    b = sum(v for s,v in d.items() if s[2] == "T")
    check(a > 0, "missing reference")
    # Maximize 1 - B/A. Assign changed A unknowns true and changed B
    # unknowns false. Shared unknowns only pull that ratio toward zero.
    high_a = a + d["!UT"] + d["!UF"] + d["!UU"]
    both = d["=UU"] if b > high_a else 0
    net = high_a - b
    denom = high_a + both
    # Maximize count(A correct, B wrong)/A. Unknown A vs correct B
    # cannot create a loss, so leave those out of the denominator.
    lost_extra = d["!UF"] + d["!UU"]
    gross = d["!TF"] + d["!TU"] + lost_extra
    def ratio(n, den):
        return dict(numerator=n, denominator=den, pct=100*n/den, below_one_percent=100*n < den)
    check(net*(a+lost_extra) <= gross*denom, "loss ordering")
    return dict(cells=dict(sorted(d.items())), count=sum(d.values()), confirmed_correct=[a,b],
                worst_net=ratio(net,denom), worst_gross=ratio(gross,a+lost_extra))


def audit(job):
    inspect = base.inspect

    def counted(left, right):
        totals = inspect(left, right)
        def grade(x):
            return "U" if x["last"] is None or x["conflict"] else ("T" if x["last"] else "F")
        for a,b in zip(left,right,strict=True):
            equal = (a["text"],a["finish"]) == (b["text"],b["finish"])
            totals[("=" if equal else "!")+grade(a)+grade(b)] += 1
        return totals

    tables = []
    report = base.report
    def capture(total, old):
        previous = report(total, old)
        r = bounds({s:v for s,v in total.items() if s.startswith(("!", "="))})
        check(r["count"] == previous["count"] and r["confirmed_correct"] == previous["confirmed_correct"]
              and r["worst_gross"]["numerator"] <= previous["upper"], "previous counts")
        tables.append((previous, r))
        return previous

    with patch.object(base,"inspect",counted), patch.object(base,"report",capture):
        old = base.audit(job)
    raw = json.dumps(old,sort_keys=True,allow_nan=False)+"\n"
    check(hashlib.sha256(raw.encode()).hexdigest() == PIN and len(tables) == 2, "S346 receipts")
    profiles = {}
    for key, prev in old["profiles"].items():
        item, = [r for source, r in tables if source is prev]
        profiles[key] = item
    return dict(original=PIN, profiles=profiles, frozen_scoring_changed=False, diagnostic_only=True)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
