"""Cross-check observed shape costs using the controller's measured context total."""
import json
from pathlib import Path
import re
import sys
from collections import Counter


def summarize(arm, summary, expected=532480):
    raw = (arm / "server.stdout").read_text(errors="replace")
    rx = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
          r"(\d+) generation requests, (\d+) generation tokens, iteration elapsed time: ([0-9.]+) ms")
    frames = [(int(i),int(n),int(t),int(b),int(d),float(ms)) for i,n,t,b,d,ms in re.findall(rx,raw)]
    count = summary["measured_steps"]
    rows = frames[-count:]
    if len(rows) != count or any(x[0]+1 != y[0] for x,y in zip(rows,rows[1:])):
        raise ValueError("incomplete engine steps")
    if sum(f[2] for f in rows) != expected:
        raise ValueError("wrong number of context tokens")
    by = {}
    for kind, keep in [("context_only",lambda t,b:t and not b),
                       ("mixed",lambda t,b:t and b),
                       ("decode_only",lambda t,b:not t and b)]:
        group = [f for f in rows if keep(f[2],f[3])]
        by[kind] = dict(steps=len(group), seconds=sum(f[5] for f in group)/1000,
                        prompt_rows=sum(f[2] for f in group), decode_rows=sum(f[4] for f in group),
                        most_common_context_sizes=Counter(f[2] for f in group).most_common(3))
    if sum(v["steps"] for v in by.values()) != count:
        raise ValueError("unaccounted steps")
    if "context_s" in summary and (
        abs(by["context_only"]["seconds"] + by["mixed"]["seconds"]-summary["context_s"]) > 1e-5 or
        abs(by["decode_only"]["seconds"]-summary["pure_decode_s"]) > 1e-5):
        raise ValueError("inconsistent time totals")
    return by


if __name__=="__main__":
    report, a, *candidates = map(Path,sys.argv[1:])
    paired = json.loads(report.read_bytes())
    if not candidates:
        g = paired["geometry"]
        if g["excess_context_rows"] != 0 or g["context_rows"] != 32*65536:
            raise ValueError("unexpected Q64 workload")
        summary = dict(measured_steps=g["steps"])
        result = {"A":summarize(a/"native",summary,g["context_rows"])}
        duration = sum(s["seconds"] for s in result["A"].values())
        if not .90 < duration / paired["wall_s"] < 1.02:
            raise ValueError("inconsistent wall time")
        result["outside_s"] = paired["wall_s"]-duration
    else:
        b, = candidates
        result = {arm:summarize(root,paired[arm]) for arm,root in
                  [("A",a/"native"),("B",b/"candidate")]}
    print(json.dumps(result, allow_nan=False))
