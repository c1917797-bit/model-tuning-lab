"""TokenWeave TP4 adaptation. Preserve 12 observed reduction zones using complete rows.

Offline diagnostic only. This never patches the model or changes HCCL settings.
"""
import argparse
import json
import os
from pathlib import Path

import audit_tw
import tw_capture as source
import tw_replay as base

WIDTH, ZONES, UNIT = 5120, 12, 64
check = source.check


def cuts(n):
    return [k for k in audit_tw.splits(n) if k % ZONES == 0 or (n-k) % ZONES == 0]


def rows(n, cut, boundaries):
    """Remove an equal whole-row run from the interior of each native zone."""
    check(0 < cut < n and len(boundaries) == ZONES+1 and boundaries[0] == 0
          and boundaries[-1] == n*WIDTH, "partitions")
    first = cut % ZONES == 0
    size = cut if first else n-cut
    check(size % ZONES == 0, "alignment")
    width = size // ZONES
    packed = []
    for left, right in zip(boundaries,boundaries[1:]):
        start = (left + WIDTH - 1) // WIDTH
        check((start+width)*WIDTH <= right, "would cross zone")
        packed.extend(range(start,start+width))
    selected = set(packed)
    other = [i for i in range(n) if i not in selected]
    result = packed + other if first else other + packed
    check(sorted(result)==list(range(n)), "not a bijection")
    return result


def detect(n, reduce, rank):
    # Identical 64-word BF16 probes repeated at every position on a rank.
    # Differences in their sums reveal position-dependent reduction behavior.
    import numpy as np
    v = np.random.default_rng(20261218+rank).standard_normal(UNIT).astype(np.float32)
    probe = (v.view(np.uint32) >> 16).astype(np.uint16).view(np.int16)
    raw = np.tile(probe,n*WIDTH//UNIT).reshape(n,WIDTH)
    got = reduce(raw).reshape(-1,UNIT)
    breaks = (np.flatnonzero((got[1:] != got[:-1]).any(axis=1))+1)*UNIT
    check(len(breaks) <= 256,"irregular probe")
    return [0]+breaks.tolist()+[n*WIDTH]


def evaluate(x,y,reduce):
    import numpy as np
    n = len(x)
    observed = detect(n,reduce,int(os.environ["RANK"]))
    expected = [n*i*WIDTH/ZONES for i in range(ZONES+1)]
    # Fail closed if observations do not fit the preregistered 12-zone geometry.
    usable = len(observed)==ZONES+1 and all(abs(v-e) <= 1024 for v,e in zip(observed,expected))
    results = dict(plugin=source.sha(__file__), boundaries=observed, eligible=usable,
                   controls=[base.compare(reduce(x),y) for _ in range(2)], trials=[])
    for cut in cuts(n):
        perm = rows(n,cut,observed) if usable else list(range(n))
        def split(data):
            return np.concatenate([reduce(data[:cut]),reduce(data[cut:])])
        plain = base.compare(split(x),y)
        # All ranks make the same number of calls, including ineligible controls.
        trial = base.compare(split(x[perm])[np.argsort(perm)],y)
        results["trials"].append(dict(cut=cut,plain=plain,permuted=trial))
    return results


def validate(root, out, previous):
    plan = audit_tw.plan(root)
    check(audit_tw.read(out.parent/"exit_code")==0, "owner failed")
    control = audit_tw.audit(root,previous)
    check(control["plan_sha"]==plan["plan_sha"] and
          all(f["baseline_exact"] and not f["viable_splits"] for f in control["frames"]),
          "require prior contiguous rejection")
    records = [audit_tw.read(out/f"rank-{r}.json") for r in range(4)]
    for rank,r in enumerate(records):
        check((r["rank"],r["physical"],r["backend"])==(rank,rank+2,"hccl")
              and r["plan_sha"]==plan["plan_sha"] and r["audit"]==source.sha(audit_tw.__file__)
              and r["source"]==source.sha(base.__file__) and len(r["frames"])==2,"replay identity")
    verdict=[]
    for j,f in enumerate(plan["frames"]):
        n = f["rows"]
        reports=[]
        for r in records:
            frame=r["frames"][j]
            check((frame["step"],frame["rows"])==(f["step"],n),"frame")
            reports.extend(frame[role] for role in source.ROLES)
        b=reports[0]["boundaries"]
        def valid(result):
            bad,first=result["bad"],result["first"]
            check(type(bad) is int and 0<=bad<=n*WIDTH and
                  ((bad==0 and first is None) or (bad>0 and type(first) is int and 0<=first<n*WIDTH)),
                  "mismatch")
            return bad
        for rep in reports:
            check(rep["plugin"]==source.sha(__file__) and rep["boundaries"]==b
                  and len(rep["controls"])==2 and all(valid(z)==0 for z in rep["controls"])
                  and [z["cut"] for z in rep["trials"]]==cuts(n),"control or order")
        confirmed=all(rep["eligible"] for rep in reports) and len(b)==ZONES+1 and all(
            abs(v-n*i*WIDTH/ZONES)<=1024 for i,v in enumerate(b))
        trials=[]
        for i,k in enumerate(cuts(n)):
            plain=[valid(rep["trials"][i]["plain"]) for rep in reports]
            trial=[valid(rep["trials"][i]["permuted"]) for rep in reports]
            check(min(plain)>0,"original split did not reproduce differences")
            if confirmed:
                rows(n,k,b)
            trials.append(dict(cut=k,plain_min_bad=min(plain),permuted_max_bad=max(trial),
                               exact=confirmed and max(trial)==0))
        verdict.append(dict(step=f["step"],rows=n,boundaries=b,confirmed=confirmed,trials=trials))
    return dict(diagnostic_only=True,plan_sha=plan["plan_sha"],frames=verdict,
                every_shape_has_exact_split=all(any(t["exact"] for t in f["trials"]) for f in verdict),
                reports=[audit_tw.identity(r) for r in records])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("candidate",type=Path)
    p.add_argument("output",type=Path)
    group=p.add_mutually_exclusive_group(required=True)
    group.add_argument("--plan-sha")
    group.add_argument("--audit-against",type=Path)
    a=p.parse_args()
    if a.audit_against:
        print(json.dumps(validate(a.candidate,a.output,a.audit_against),sort_keys=True))
    else:
        # Private replay only. Retain the original capture pins and process-group contract.
        base.evaluate=evaluate
        base.run(a.candidate,a.output,a.plan_sha)
