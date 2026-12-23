"""Time before first logged iteration, separate from inference."""
from datetime import datetime
import json
from pathlib import Path
import re
from statistics import median
import sys

import window130 as w

FIRST = re.compile(rb"INFO (12-2[23] [0-9:]{8}) .*?Engine 000: Iteration\(0\): ")


def start_seconds(start, end, lines):
    stamps = [s for row in lines for s in FIRST.findall(row)]
    if not stamps:
        return None
    w.require(len(stamps)==1, "duplicate first iteration")
    t = int(datetime.strptime("2026-"+stamps[0].decode()+"+0000", "%Y-%m-%d %H:%M:%S%z").timestamp())
    w.require(start<=t<=end, "first iteration outside owner")
    return t-start


def report(d):
    stats = w.accounting(d.parent)
    times = {}
    seen = []
    missing = 0
    for p in sorted(d.parent.glob("tw[0-9]*.*/started_target_clock")):
        root = p.parent
        start = w.ts(p)
        if not w.BEGIN<=start<w.END or ".physical-" in root.name or not (root/"ended_target_clock").exists():
            continue
        label = w.group(root)
        if label not in ("Aobs","Bobs","measure","verify"):
            continue
        end = w.ts(root/"ended_target_clock")
        service, = root.glob("*/ENTRY_PLAN.json")
        folder = service.parent
        files = [folder/("server."+x) for x in ("stdout","stderr")]
        lines = (row for path in files if path.is_file() for row in w.raw(path).splitlines() if b"Iteration(0)" in row)
        cost = start_seconds(start, end, lines)
        if cost is None:
            missing+=1
            continue
        seen.append((root.name,cost))
        times.setdefault(label,[]).append(cost)
    w.require(sum(stats["by_kind"][k] for k in ("Aobs","Bobs","measure","verify")) == len(seen)+missing,
              "owner reconciliation")
    obs = times["Aobs"]+times["Bobs"]
    return dict(observers=len(obs),observer_sum_s=sum(obs),observer_median_s=median(obs),
                observer_share_of_all_tp4=sum(obs)/stats["total_seconds"],
                available=len(seen),missing=missing,
                by_kind={k:dict(n=len(v),minimum=min(v),maximum=max(v),median_s=median(v),
                                 total_s=sum(v)) for k,v in times.items()},
                receipt=w.sha256(json.dumps(seen).encode()).hexdigest(),
                scope="Seconds from owner start through first logged warm-up iteration. "
                      "Includes setup and the first iteration, never subtract from a measured benchmark.")


if __name__=="__main__":
    print(json.dumps(report(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
