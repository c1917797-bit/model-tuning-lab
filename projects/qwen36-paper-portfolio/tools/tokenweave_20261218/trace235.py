"""Place first token and MTP packet differences on the observed 64K time line."""
import json
from pathlib import Path
import sys
import order174
from q64_audit import check,read,digest
from drift172 import difference


def locate(obj,key,pos):
    for j,w in enumerate(obj["rows"][key]["widths"]):
        if pos<=w:
            step=obj["start"][key]+j
            return dict(step=step+1,offset=pos,frame=obj["frames"][step])
        pos-=w
    raise ValueError(key)


def analyze(e,report):
    check(digest(report)=="5d3ce2aaf231b2331f7217e08669263e330fb88d5ee731c4df2e87e11438aa63","review")
    job=e/"tw202-pairs.bound235.mTmLt88T"
    arms=[]
    for arm,run in zip(("a1","a2","b1"),read(report)["runs"],strict=True):
        src=job/f"bound235-64-{arm}-mtmlt88t.json"
        check(digest(src)==run["audit"],"arm pin")
        r=read(src)
        p=e/r["owner"]/("native" if arm[0]=="a" else "candidate")
        arms.append(order174.packets(p,64,r["client"]))
    a,b,c=arms
    check(order174.compare(a,b)["matched"]==32 and a["frames"]==b["frames"]
          and a["start"]==b["start"]==c["start"] and a["order"]==b["order"]==c["order"],"alignment")
    rows=[]
    for k in a["order"]:
        left,right=[z["rows"][k] for z in (a,c)]
        j=difference(left["widths"],right["widths"])
        pos=difference(left["ids"],right["ids"])
        if j is not None or pos is not None:
            rows.append(dict(key=k,position=pos,width_step=None if j is None else a["start"][k]+j,
                             token_steps=None if pos is None else [locate(z,k,pos) for z in (a,c)]))
    return dict(rows=rows,first_frame=difference(a["frames"],c["frames"]),
                last_prefill=max(i for i,f in enumerate(a["frames"],1) if f[0]),
                inferred=True,formal=False)


if __name__=="__main__":
    print(json.dumps(analyze(*map(Path,sys.argv[1:])),sort_keys=True))
