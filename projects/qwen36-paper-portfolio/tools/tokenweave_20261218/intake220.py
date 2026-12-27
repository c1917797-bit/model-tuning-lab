"""Where did the first observable intake difference occur? Offline only."""
from collections import Counter
import json
from pathlib import Path
import sys

from align192 import geometry
from matrix211 import FINAL
from observe214 import stream
from q64_audit import check, digest, read
from read170 import manifest
from review200 import OLD
from roll187 import STAGES, interval


def batch_rows(root, i, score):
    if i == 38:
        requests, ids, trace, partition = stream(root, score)
        edges = partition["boundaries"]
        for j, req in enumerate(requests):
            steps = [x[1:] for x in trace[edges[j]:edges[j+1]]]
            yield ids[32*j][0], req, steps, partition["gaps"][j], score[32*j:32*j+32]
    else:
        pos = 0
        for frame in geometry(root):
            pos2 = pos + min(32, len(score)-pos)
            check(pos2 > pos and frame["first"] == score[pos]["ordinal"], "batch start")
            yield frame["first"], frame["request"], frame["steps"], frame["gap"], score[pos:pos2]
            pos = pos2
        check(pos == len(score), "batch end")


def category(x, y):
    check(x[:2] == y[:2] and len(x[4]) == len(y[4]) > 0, "inputs")
    a, b = x[2], y[2]
    check(a[0][0] and b[0][0] and not a[0][2] and not b[0][2], "initial prefill")
    if a[0] != b[0]:
        return "start"
    if a == b and x[3] == y[3]:
        return "identical"
    if [r for r in a if r[0]] == [r for r in b if r[0]] and x[3] == y[3]:
        return "decode_only"
    if len(a) > 1 and len(b) > 1 and a[1] != b[1]:
        return "second"
    return "later"


def direction(a, b, label):
    if label not in ("start", "second"):
        return label
    j = int(label == "second")
    n, c, d, g = a[2][j]
    m, t, e, h = b[2][j]
    # Compare prefill counts only where both the decode demand and the
    # aggregate reuse gap agree, and token volume moves in the same direction.
    if (d,g) != (e,h) or a[3] != b[3] or (n-m)*(c-t) <= 0:
        return label + "_other"
    return label + ("_smaller" if m < n else "_larger")


def stats(a, b):
    label = category(a, b)
    counts = Counter(packets=1, rows=len(a[4]), native_multi=int(a[2][0][0] > 1),
                     plugin_multi=int(b[2][0][0] > 1))
    lost = []
    for u, v in zip(a[4], b[4], strict=True):
        check(u["ordinal"] == v["ordinal"], "order")
        changed = u["ids"] != v["ids"]
        if not changed:
            check((u["text"],u["finish"],u["correct"]) == (v["text"],v["finish"],v["correct"]), "same IDs")
        if u["correct"] and not v["correct"]:
            lost.append(u["ordinal"])
        counts["changed"] += int(changed)
        counts["won"] += int(v["correct"] and not u["correct"])
    counts["lost"] = len(lost)
    counts["changed_packets"] = int(counts["changed"] > 0)
    return direction(a, b, label), counts, lost


def inspect(l, report):
    check(digest(report) == FINAL, "MMLU audit")
    old = l.parent/OLD
    out = {}
    for k, ref in read(report)["profiles"].items():
        check(ref["indices"] == list(STAGES), "stages")
        cases = {}
        total = Counter()
        lost = []
        exceptions = []
        for i, pin in zip(STAGES, ref["receipts"], strict=True):
            if i < 20:
                job = l/"tw200-fill.Sf0MITCl"
            elif i <= 95:
                job = old/"tw180-release.PXYluumt"
            else:
                job = l/"tw195-resume.4gXHL2fW"
            folder = job/k/f"part-{i:03d}"
            scores = [read(folder/(a+".score.json")) for a in "AB"]
            check(manifest(folder, [s["owner"] for s in scores]) == pin, "sealed pair")
            arms = []
            lo, hi = interval(i)
            for name, s in zip(("native","candidate"), scores):
                home = old if i < 20 and name == "native" else job.parent
                root = home/s["owner"]/name
                check(len(s["scored"]) == hi-lo, "size")
                arms.append(list(batch_rows(root, i, s["scored"])))
            for x, y in zip(*arms, strict=True):
                key, n, losses = stats(x, y)
                cases.setdefault(key, Counter()).update(n)
                total.update(n)
                lost.extend(losses)
                if key != "identical":
                    exceptions.append(dict(stage=i, first=x[0], reason=key,
                                           initial=[x[2][0][0],y[2][0][0]],
                                           changed=n["changed"], lost=losses,
                                           second=[x[2][1],y[2][1]] if key.startswith("second") else None))
        check(total["packets"] == 439 and total["rows"] == ref["count"] == 14042
              and total["changed"] == 14042-ref["exact"] and lost == ref["frozen"]["lost"], "totals")
        out[k] = dict(total=total, cases=cases, exceptions=exceptions)
    check(set(out) == {"32","64"}, "profiles")
    return dict(profiles=out, accepted=False, internal_order_observed=False)


if __name__ == "__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
