"""Counts for the already audited Q64 service pair. No step reconstruction."""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


def arrival_counts(schedule, left, right, receipt):
    raw = schedule.read_bytes()
    if hashlib.sha256(raw).hexdigest() != "e3cc71ca62cd41f86dd60da26c64365ed359da16590c3116fa65399aeef56fb1":
        raise ValueError("SSE reader drift")
    spec = importlib.util.spec_from_file_location("reader", schedule)
    a = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(a)
    # Use only the SSE validator and rank arithmetic, not Q32 batch inference.
    a.PROMPT, a.APC = 65536, 0
    report = json.loads(receipt.read_bytes())
    a.require(report["owner"] == right.name and report["B"]["measured_apc"] == 0
              and left.name == "q64cap-A-natural02.yGux2Bo8", "unmatched audit")
    keys = ["warmup-00", "warmup-01"]+[f"request-{i:02}" for i in range(32)]
    x, y = [[a.read_case(root/"client"/key, cold=True) for key in keys]
            for root in (left/"native", right/"candidate")]
    changed, equal_width, first_token, same_cut = [], 0, 0, 0
    for i,(l,r) in enumerate(zip(x,y)):
        a.require(l["request"] == r["request"], "request drift")
        d = a.first_diff(l["ids"],r["ids"])
        if d is not None:
            changed.append(dict(key=keys[i], first_difference=d+1))
        if i >= 2 and d is not None:
            width = a.first_diff(l["widths"],r["widths"])
            equal_width += l["widths"] == r["widths"]
            first_token += d == 0
            same_cut += width is not None and sum(l["widths"][:width]) == d
    a.require(changed == report["first_differences"],"SSE and audit differ")
    return dict(order={k:a.displacement(a.ranks(x[2:],k), a.ranks(y[2:],k))
                       for k in ("submit","first")},
                measured_exact=report["measured_exact"], first_token_differences=first_token,
                diverged_with_equal_widths=equal_width, difference_at_first_width_change=same_cut,
                same_schedule_certified=False, causal_attribution=False)


if __name__=="__main__":
    print(json.dumps(arrival_counts(*map(Path,sys.argv[1:])),sort_keys=True))
