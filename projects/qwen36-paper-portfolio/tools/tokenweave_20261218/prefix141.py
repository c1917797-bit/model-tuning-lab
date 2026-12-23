"""Bound exact causal prefix reuse in both frozen waves without returning inputs."""
from collections import Counter
import json
from pathlib import Path
import sys
import free_compare as fc
import risk138 as history

A = {32768: "ppas-q32-A-probe02.zpMY6PPS", 65536: "q64cap-A-natural02.yGux2Bo8"}


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def bound(warm, rows, cached):
    # A previous row can supply a prefix only up to the longest common
    # prefix. Unlimited live storage, even for ongoing partial prefills.
    seen = list(warm)
    lengths = []
    for row in rows:
        k = max((common(row, old) for old in seen), default=0)
        if k < cached or cached < 0:
            raise ValueError("unexplained APC hit")
        lengths.append(k)
        seen.append(row)
    return dict(possible=dict(Counter(lengths)), incremental=sum(lengths)-cached*len(rows),
                cached=cached*len(rows), minimum_compute=sum(map(len, rows))-sum(lengths))


def read(folder, n):
    result = fc.read(folder/"CLIENT_RESULT.json")
    cases = result["warmups"]+result["measured"]
    fc.check(len(result["warmups"]) == 2 and len(cases) == 34, "wave")
    receipt = [fc.case(folder/k, case, n, j >= 2)
               for j, (k, case) in enumerate(zip(fc.KEYS, cases))]
    fc.check(fc.sha("".join(c["request"] for c in receipt).encode()) == fc.INPUTS[n][1], "request identity")
    prompts = [fc.read(folder/k/"request.json")["prompt"] for k in fc.KEYS]
    fc.check(all(len(p) == n and all(type(t) is int for t in p) for p in prompts), "prompt")
    return prompts


def audit(d):
    out = {}
    for n, owner in A.items():
        key = "Q"+str(n//1024)
        b = history.RUNS[key][0]
        p = read(d.parent/owner/"native/client", n)
        fc.check(p == read(d.parent/b/"candidate/client", n), "different prompts")
        val = bound(p[:2], p[2:], fc.INPUTS[n][2])
        rev = bound(p[:2], p[:1:-1], fc.INPUTS[n][2])
        fc.check(val["minimum_compute"] == rev["minimum_compute"], "prefix tree")
        out[key] = val
    return out


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve()), sort_keys=True))
