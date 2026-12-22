"""Audit four independent replays of a sealed 13-request FIA capture."""
import json
from math import isfinite
from pathlib import Path
from statistics import median
import subprocess
import sys

import qbuffer36 as q
from receipts33 import verify, read, digest, check

SOURCE = "228a221874f25a146394e482638c302b3420313165007cd78c4a118408a070e6"


def aggregate(records):
    check([d["rank"] for d in records] == list(range(4)), "rank coverage")
    samples = [(d["rank"], r) for d in records for r in d["layouts"]]
    result = {}
    for arm in q.ARMS:
        rows = [r["arms"][arm] for _, r in samples]
        for a in rows:
            check(isfinite(a["median_ms"]) and a["median_ms"] > 0 and
                  0 <= a["different_measured"] <= min(q.REPS, a["different_calls"]) and
                  a["different_calls"] <= a["different_measured"] + q.WARM and
                  0 <= a["changed_slot11"] <= a["changed_vs_live"] and
                  a["different_calls"] <= a["changed_vs_live"] <= a["different_calls"]*25*6*256,
                  "time or drift counts")
        totals = {k:sum(a[k] for a in rows) for k in (
            "calls", "measured", "different_calls", "different_measured", "changed_vs_live",
            "changed_slot11", "changed_vs_repeat")}
        totals.update(median_of_medians_ms=median(a["median_ms"] for a in rows),
                      unstable=[[i, r["block"], r["layout"]] for i, r in samples
                                if r["arms"][arm]["unique_measured"] > 1],
                      mismatch_by_rank=[sum(r["arms"][arm]["different_calls"]
                                            for i,r in samples if i==j) for j in range(4)],
                      mismatch_by_layout={l:sum(r["arms"][arm]["different_calls"]
                                                for _,r in samples if r["layout"]==l)
                                          for l in q.LAYOUTS},
                      changed_by_row=[sum(a["changed_rows"][j] for a in rows) for j in range(25)])
        if arm != "native":
            check(all(isfinite(a["median_extra_ms"]) and 0 <= a["wins_vs_native"] <= q.REPS
                      for a in rows), "paired measurements")
            totals.update(paired_extra_ms=median(a["median_extra_ms"] for a in rows),
                          wins=sum(a["wins_vs_native"] for a in rows))
        result[arm] = totals
    return dict(arms=result, blocks=len(samples), total_calls=sum(x["calls"] for x in result.values()),
                numerical_approval=False, fix_proven=False, formal=False, scope="one captured batch")


def audit(root, run, doc):
    q.verify()
    check(run.parent == root and digest(Path(q.__file__)) == SOURCE, "replay source or root")
    records = []
    items = doc["paper36"]["single_receipts"]
    check([row["card"] for row in items] == list(range(2,6)), "physical card coverage")
    for i, item in enumerate(items):
        check(verify(root.parent, run, doc["boot_id"], item) == item["admission"], "admitted owner")
        owner = root.parent/item["owner"]
        subprocess.run(["sha256sum", "--quiet", "-c", str(run/("tw30-"+item["slug"]+".evidence"))],
                       cwd=owner, check=True)
        path = owner/"qbuffer36.json"
        check(digest(path) == item["result"], "sealed result")
        data = read(path)
        check(data["source"] == SOURCE and data["sources"] == q.PINS and
              data["rank"] == i and data["physical"] == i+2 and
              data["manifest"] == doc["paper31"]["capture"]["rank_sha256"][i] and
              data["measured"] == q.REPS and data["warmup"] == q.WARM, "capture, rank or source")
        verdict = q.verdict(data["layouts"])
        check(all(data[k] == v for k,v in verdict.items()) and
              item["audit_return"] == (0 if verdict["exact"] else 2), "recomputed verdict")
        records.append(data)
    return aggregate(records)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]), Path(sys.argv[2]), read(Path(sys.argv[3]))),
                     sort_keys=True, allow_nan=False))
