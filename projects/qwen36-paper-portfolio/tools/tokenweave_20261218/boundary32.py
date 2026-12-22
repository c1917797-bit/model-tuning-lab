"""Read the sealed Q64 witness. Do not equate conditional K64 with causality."""
from collections import Counter
import json
from pathlib import Path
import sys
import witness27 as w
from witness27 import z, n, p, check

PINS = {
    "witness27.py": "31c578af510bfba08e1d3e955d581a4f1d1720d2d3076447fd121ff3d7c33431",
    "probe23.py": "0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd",
    "tw27-witness.json": "9882d617ff677b28f8471245ad21a268d3bdca52da43fe0c13f1e5ab93853698",
}


def classify(a, r):
    # Only use rows with observed identical input and rank-local words.
    prior = p.contrast(a, r)
    if not prior["same_input"] or not prior["same_local"]:
        return None
    x, y = prior["conditional_k64"]
    def coarsen(parts, width):
        out = []
        for i, lo, hi in parts:
            group = i // width
            if out and out[-1][0] == group:
                check(lo == out[-1][-1], "signature gap")
                out[-1][-1] = hi
            else:
                out.append([group, lo, hi])
        check(out[0][1] == 0 and out[-1][-1] == 5120, "row width")
        return out
    loc, other = a["loc"], r["loc"]
    return dict(observed_change=not prior["same_reduced"],
                changes=dict(k64=x != y,
                             quarter=coarsen(x, 3) != coarsen(y, 3),
                             half=coarsen(x, 6) != coarsen(y, 6),
                             row=loc["row"] != other["row"],
                             height=loc["length"] != other["length"]))


def audit(d):
    root, here = d.parent, d/"tw19wd"
    check(Path(__file__).resolve().parent == z.HERE == here, "site")
    check(all(z.digest(here/f) == h for f, h in PINS.items()), "pins")
    def owner(side):
        found = list(root.glob("tw27-"+side+"64.*"))
        check(len(found) == 1, "unique original owner")
        return found[0]
    ctx, receipts = z.setup(d/"pressure02", d/"natural-q64.QArrOr70/private/frozen.json",
                            "e1062a0b4622f2c11cd988fa8cabb896856dda9516f854d35be4551eb48bf42e")
    A = z.inspect(ctx, owner("a"), "Aobs", receipts)
    native, C = n.prepare(ctx, owner("c"), receipts)
    R = n.inspect(native, owner("r"))
    for arm in (A, C, R):
        w.g.geometry(arm)
    arms = dict(A=A[0], C=C[0], R=R[0])
    report = w.compare(arms, n.compare(native, C, R))
    check(report == json.loads((here/"tw27-witness.json").read_bytes()) and report["replay_exact"],
          "witness replay")
    groups = {}
    for key in w.KEYS:
        for pos in w.ANCHORS:
            a, c, r = (arms[k][2][key, pos] for k in "ACR")
            check(p.contrast(c, r)["first_observed"] == "equal", "candidate vs same order")
            check(not a["loc"]["split"] and not r["loc"]["split"], "native path")
            sample = classify(a, r)
            if sample is None:
                continue
            for bucket in ["all", "zero" if pos == 0 else "later"]:
                group = groups.setdefault(bucket, {})
                for field, differs in sample["changes"].items():
                    verdict = ("different" if differs else "same")+"_"+(
                        "changed" if sample["observed_change"] else "unchanged")
                    group.setdefault(field, Counter())[verdict] += 1
    counts = report["pairs"]["AR"]
    for table in groups["all"].values():
        check(sum(table.values()) == counts["equal"]+counts["all_reduce"] and
              table["different_changed"]+table["same_changed"] == counts["all_reduce"],
              "coverage")
    return dict(pins=PINS, native_pairs=groups,
                filtered=counts.get("input", 0)+counts.get("local_projection", 0),
                sparse=True, causal=False, acceptance=False, formal=False)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1]).resolve(strict=True)), sort_keys=True))
