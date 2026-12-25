"""Cross-check free 32K and 64K native/candidate runs without mixing scores."""
from collections import Counter
import json
from pathlib import Path
import sys
from align192 import geometry
from q64_audit import check,read,digest
from roll187 import snapshot


def cells(frames,rows):
    check(len(frames)==len(rows)==4,"four arms")
    out={k:Counter() for k in ("native","32","64")}
    for a,b,c,d in zip(*rows,strict=True):
        j=a["ordinal"]
        check(j==b["ordinal"]==c["ordinal"]==d["ordinal"],"input order")
        entry=[frame.get(j) for frame in frames]
        known=[x["request"] for x in entry if x is not None]
        check(len(set(known))<=1,"different input")
        for label,left,right,other in (("native",0,2,None),("32",0,1,2),("64",2,3,0)):
            v=out[label]
            x,y=entry[left],entry[right]
            relation="unknown"
            if x is not None and y is not None:
                relation="same" if x["prefill"]==y["prefill"] and x["gap"]==y["gap"] else "different"
            v["rows"]+=1
            v[relation]+=1
            ordered=(a,b,c,d)
            a1,b1=ordered[left],ordered[right]
            if a1["ids"]==b1["ids"]:
                check(a1["text"]==b1["text"] and a1["finish"]==b1["finish"],"decode")
                continue
            v["changed"]+=1
            v[relation+"_changed"]+=1
            if other is None:
                continue
            other_id=ordered[other]["ids"]
            matches="native" if other_id==a1["ids"] else "candidate" if other_id==b1["ids"] else "neither"
            v["other_native_equals_"+matches]+=1
            if entry[other] is not None and x is not None and y is not None:
                same=[u["prefill"]==entry[other]["prefill"] and u["gap"]==entry[other]["gap"] for u in (x,y)]
                if same[0]!=same[1]:
                    target="native" if same[0] else "candidate"
                    v["unique_shape_match"]+=1
                    v["prediction_ok"]+=int(target==matches)
    return out


def packets(job,profile,stage,arm):
    path=job/str(profile)/f"part-{stage:03d}"/(arm+".score.json")
    owner=read(path)["owner"]
    root=job.parent/owner/("native" if arm=="A" else "candidate")
    try:
        g=geometry(root)
    except ValueError as exc:
        if str(exc) not in ("ambiguous search","no unique packet alignment"):
            raise
        return {}
    result={}
    for frame in g:
        n=len(read(root/("batch-%05d"%frame["first"])/"REQUEST.json")["prompt"])
        for j in range(frame["first"],frame["first"]+n):
            check(j not in result,"row collision")
            result[j]=frame
    return result


def census(job,mapping,through):
    catalog=read(mapping)
    check(through in range(20,123,3),"limit")
    order=((32,"A"),(32,"B"),(64,"A"),(64,"B"))
    totals={k:Counter() for k in ("native","32","64")}
    shapes={}
    for i in range(20,through+1,3):
        frames=[packets(job,k,i,a) for k,a in order]
        shapes[i]=frames
    summaries={str(k):snapshot(job,catalog,k,through)["builds"][-1] for k in (32,64)}
    details=[]
    for i,frames in shapes.items():
        rows=[]
        for k,a in order:
            part=job/str(k)/f"part-{i:03d}"
            summary=summaries[str(k)]
            check(digest(part/"results.sha256")==summary["receipts"][summary["indices"].index(i)],"changed")
            records=read(part/(a+".score.json"))["scored"]
            index=order.index((k,a))
            check(not frames[index] or sorted(frames[index])==[x["ordinal"] for x in records],"boundary")
            rows.append(records)
        group=cells(frames,rows)
        details.append(dict(stage=i,counts=group))
        for label in totals:
            totals[label].update(group[label])
    for k,item in summaries.items():
        check(totals[k]["rows"]==item["count"] and totals[k]["changed"]==item["count"]-item["exact"],"denominator")
    return dict(through=through,totals=totals,by_part=details,summaries=summaries,lossless=False)


if __name__=="__main__":
    job,mapping,limit=sys.argv[1:]
    print(json.dumps(census(Path(job),Path(mapping),int(limit)),sort_keys=True,allow_nan=False))
