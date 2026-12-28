"""Read the two frozen native arms and archived rc2 by exact input. No grading changes."""
from collections import Counter
import json
from pathlib import Path
import sys
from proof310 import answers, read, need
from capacity223 import OLD, STAGES, FINAL, manifest


def native(l,ref,k,i):
    old=l.parent/OLD
    job=(l/"tw200-fill.Sf0MITCl" if i<20 else
         old/"tw180-release.PXYluumt" if i<=95 else l/"tw195-resume.4gXHL2fW")
    part=job/k/f"part-{i:03d}"
    a,b=[read(part/(arm+".score.json")) for arm in "AB"]
    need(ref["indices"]==list(STAGES) and manifest(part,[a["owner"],b["owner"]])==
         ref["receipts"][ref["indices"].index(i)],"source")
    return (old if i<20 else job.parent)/a["owner"]/"native",a["scored"]


def evaluate(l,review):
    ref=read(review,FINAL)["profiles"]
    sample=read(l/"tw308-complete.BaaIhrSG/all.json",
                "bfc8ca86e38d1d023dba95c0fecd471d5357e96bcca0525a7ae1f12c4db50d65")
    totals=Counter()
    by_id={}
    for i in STAGES:
        (x,a),(y,b)=[native(l,ref[k],k,i) for k in ("32","64")]
        for u,v in zip(a,b,strict=True):
            j=u["ordinal"]
            need(j==v["ordinal"] and j not in by_id,"join")
            by_id[j]=(i,u,v)
            totals["rows"]+=1
            if u["ids"]!=v["ids"]:
                totals["different"]+=1
                if u["correct"]!=v["correct"]:
                    totals["only32" if u["correct"] else "only64"]+=1
            else:
                need((u["text"],u["finish"],u["correct"])==(v["text"],v["finish"],v["correct"]),"labels")
    need(totals["rows"]==14042 and totals["different"]==298,"full native coverage")
    selected=Counter()
    records=[]
    for s in sample["services"]:
        if s["profile"]!=32:
            continue
        i=s["index"]
        (x,_),(y,_)=[native(l,ref[k],k,i) for k in ("32","64")]
        z=l/s["owner"]/"candidate"
        changed=[]
        groups=Counter()
        targets=[]
        for f in sorted(z.glob("batch-*")):
            first=int(f.name.split("-")[-1])
            req=read(f/"REQUEST.json")
            rows=[answers(root/f.name,req) for root in (x,y,z)]
            for j,(aa,cc,bb) in enumerate(zip(*rows,strict=True),first):
                ii,old,other=by_id[j]
                need(ii==i and (aa[0]==cc[0])==(old["ids"]==other["ids"]),"ordinal")
                groups["rows"]+=1
                if aa==bb:
                    groups["same_as_32"]+=1
                    continue
                changed.append(j)
                kind=("native_agree" if aa==cc else
                      "same_as_64" if bb==cc else "third_result")
                groups[kind]+=1
                if j in s["lost"]:
                    targets.append(dict(ordinal=j,kind=kind,native_correct=[old["correct"],other["correct"]],
                                        native_missing=[old["missing"],other["missing"]],
                                        lengths=[len(x[0]) for x in (aa,cc,bb)]))
        need(changed==s["changed"] and groups["rows"]==s["count"] and
             [t["ordinal"] for t in targets]==s["lost"],"exact cases")
        selected.update(groups)
        records.append(dict(index=i,native32=x.parent.name,native64=y.parent.name,rc2=z.parent.name,
                            groups=groups,losses=targets))
    need(selected["rows"]==1626 and selected["same_as_32"]==1563 and
         sum(selected[k] for k in ("native_agree","same_as_64","third_result"))==63,"selected count")
    return dict(native32_vs_native64=totals,selected=selected,records=records,formal=False,lossless=False)


if __name__=="__main__":
    print(json.dumps(evaluate(*map(Path,sys.argv[1:])),sort_keys=True))
