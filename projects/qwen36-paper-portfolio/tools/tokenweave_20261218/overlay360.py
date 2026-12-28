"""Compare the input-only first-two-step forecast with three actual deployments.

The seven archived shards were selected by loss, not by schedule. Do not mix
the measured outputs to construct a synthetic score or a new candidate.
"""
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys

import cohort355
import proof310
import review308
from align192 import geometry
from frontier358 import FINAL, WHEEL, batch_rows, classify, runtime, stats
from proof310 import answers, read, need


def assess(prompts, histories, a, b, c, chunk):
    ab, ac = (classify(prompts, h, a, z, chunk)
              for h, z in zip(histories, (b, c), strict=True))
    x, y = ab["case"].split("/")
    x2, z = ac["case"].split("/")
    need(histories[0] == histories[1] and x == x2 and ab["predicted"] == ac["predicted"],
         "native or input forecast drift")
    need({x,y,z} <= {"full","multi","short"}, "unresolved classification")
    return "/".join((x,y,z)), ab["predicted"]


def same_prefill(a, b):
    return a[3] == b[3] and [s for s in a[2] if s[0]] == [s for s in b[2] if s[0]]


def diff(first, x, y):
    changed = []
    for i, (p, q) in enumerate(zip(x, y, strict=True), first):
        need((p == q) == (p[0] == q[0]), "equal IDs but metadata changed")
        if p != q:
            changed.append(i)
    return set(changed)


def shard(l, ref, rec, chunk, control, cases, exceptions):
    roots, scores = cohort355.sources(l, ref, rec)
    i = rec["index"]
    left, right = [batch_rows(r,i,s) for r,s in zip(roots[:2],scores,strict=True)]
    history = [set(), set()]
    observed = set()
    total = Counter()
    for a,b,frame in zip(left,right,geometry(roots[2]),strict=True):
        c = tuple(frame[key] for key in ("first","request","steps","gap"))
        first = a[0]
        folder = f"batch-{first:05d}"
        request = read(roots[0]/folder/"REQUEST.json")
        prompts = request["prompt"]
        tag, forecast = assess(prompts,history,a,b,c,chunk)
        _, raw, lost = stats(a,b)
        aa,bb,cc = [answers(r/folder,request) for r in roots]
        old, now, bc = diff(first,aa,bb), diff(first,aa,cc), diff(first,bb,cc)
        need(raw["changed"] == len(old) and not observed & now, "output count")
        observed.update(now)
        new_lost = sorted(now.intersection(rec["lost"]))
        counts = Counter(packets=1, rows=len(prompts), old_changed=len(old), rc2_changed=len(now),
                         old_lost=len(lost), rc2_lost=len(new_lost), old_vs_rc2=len(bc),
                         recovered=len(old-now), introduced=len(now-old), retained=len(now & old),
                         prefill_A_C_equal=int(same_prefill(a,c)),
                         prefill_B_C_equal=int(same_prefill(b,c)))
        total.update(counts)
        cases[tag].update(counts)
        if now or lost or new_lost:
            exceptions.append(dict(shard=i, first=first, case=tag, predicted=forecast,
                                   actual=[v[2][:2] for v in (a,b,c)], counts=counts,
                                   lost_before=lost, lost_after=new_lost))
    need(sorted(observed) == rec["changed"] == sorted(control) and
         total["rc2_lost"] == len(rec["lost"]) and total["old_lost"] == 1 and
         total["rows"] == rec["count"] and total["rows"]-total["old_changed"] == rec["original"]
         and total["rows"]-total["rc2_changed"] == rec["ids"], "cohort mismatch")
    return total


def audit(l, review, chunk):
    refs = read(review, FINAL)["profiles"]
    sample = read(l/"tw308-complete.BaaIhrSG/all.json", cohort355.SUMMARY)
    records = sample["services"]
    need(sample["wheel"] == review308.WHEEL and sample["profiles"] == review308.totals(records)
         and {(r["profile"],r["index"]) for r in records} == review308.CASES.keys()
         and len(records) == 7, "deployment roster")
    proof = proof310.audit(l)
    control = {(r["profile"],r["shard"]):set(r["first_difference_one_based"]) for r in proof["records"]}
    profiles = {}
    for key in ("32","64"):
        cases, exceptions = defaultdict(Counter), []
        total = Counter()
        for rec in records:
            if str(rec["profile"]) == key:
                ids = control.get((int(key),rec["index"]),set())
                total.update(shard(l,refs[key],rec,chunk,ids,cases,exceptions))
        profiles[key] = dict(total=total,cases=cases,exceptions=exceptions)
    need(sum(p["total"]["rc2_changed"] for p in profiles.values()) == proof["reproduced"],
         "unverified rc2 difference")
    return dict(order=["native",WHEEL,review308.WHEEL],profiles=profiles,
                selected_by_legacy_regression=True, formal=False, new_inference=False)


if __name__ == "__main__":
    l, ref, *paths = map(Path, sys.argv[1:])
    print(json.dumps(audit(l,ref,runtime(*paths)), sort_keys=True, allow_nan=False))
