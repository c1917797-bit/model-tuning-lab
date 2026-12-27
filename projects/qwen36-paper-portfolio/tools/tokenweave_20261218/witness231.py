"""Offline independent native witnesses for changed free MMLU sequences."""
from collections import Counter
import json
from pathlib import Path
import sys
from intake220 import batch_rows, category, check, digest, FINAL, interval, manifest, OLD, read, STAGES


def batches(l, k, i, pin):
    old=l.parent/OLD
    job=(l/"tw200-fill.Sf0MITCl" if i<20 else
         old/"tw180-release.PXYluumt" if i<=95 else l/"tw195-resume.4gXHL2fW")
    folder=job/k/f"part-{i:03d}"
    scores=[read(folder/(a+".score.json")) for a in "AB"]
    check(manifest(folder,[s["owner"] for s in scores])==pin,"sealed A/B")
    lo,hi=interval(i)
    for name,s in zip(("native","candidate"),scores,strict=True):
        home=old if i<20 and name=="native" else job.parent
        check(len(s["scored"])==hi-lo and s["arm"]==("A" if name=="native" else "B"),"arm")
        yield list(batch_rows(home/s["owner"]/name,i,s["scored"]))


def layout(x):
    return [step for step in x[2] if step[0]],x[3]


def signature(r):
    return r["ids"],r["text"],r["finish"],r["correct"]


def inspect(l, report):
    check(digest(report)==FINAL,"final scores")
    profiles=read(report)["profiles"]
    keys=["32","64"]
    check(all(profiles[k]["indices"]==list(STAGES) for k in keys),"indices")
    out={}
    for k in keys:
        out[k]=dict(counts=Counter(),regressions=[],unmatched=[],same_layout_conflicts=[])
    for pos,i in enumerate(STAGES):
        packs=[list(batches(l,k,i,profiles[k]["receipts"][pos])) for k in keys]
        for j,k in enumerate(keys):
            ref=profiles[k]
            dst=out[k]
            c=dst["counts"]
            for a,b,x in zip(*packs[j],packs[1-j][0],strict=True):
                check(a[:2]==b[:2]==x[:2],"inputs across deployments")
                reason=category(a,b)
                matched=layout(b)==layout(x)
                exact=category(b,x)=="identical"
                n=0
                for u,v,w in zip(a[4],b[4],x[4],strict=True):
                    idx=u["ordinal"]
                    check(idx==v["ordinal"]==w["ordinal"],"identity")
                    same=signature(v)==signature(w)
                    c["rows"]+=1
                    if matched:
                        c["same_layout"]+=1
                        if not same:
                            dst["same_layout_conflicts"].append(idx)
                    if u["ids"]==v["ids"]:
                        continue
                    check(reason in ("start","second"),"first deviation")
                    n+=1
                    c["changed"]+=1
                    label=("same_steps" if exact and same else "same_prefill" if matched and same
                           else "other_layout" if same else "no_match")
                    c[label]+=1
                    lost=idx in ref["frozen"]["lost"]
                    aux=idx in ref["diagnostic_ordinals"]["explicit_loss"]
                    if lost or aux:
                        dst["regressions"].append([i,idx,lost,aux,label])
                if n and not matched:
                    dst["unmatched"].append([i,a[0],n])
    for k in keys:
        c=out[k]["counts"]
        check(c["rows"]==14042 and c["changed"]==14042-profiles[k]["exact"],"coverage")
        x=out[k]["regressions"]
        check([t[1] for t in x if t[2]]==profiles[k]["frozen"]["lost"] and
              [t[1] for t in x if t[3]]==profiles[k]["diagnostic_ordinals"]["explicit_loss"],"losses")
    return dict(other_native_only=True,profiles=out,accepted=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
