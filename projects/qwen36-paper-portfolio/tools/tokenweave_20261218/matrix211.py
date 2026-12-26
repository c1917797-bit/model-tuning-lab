"""Join the separately sealed baseline and release windows without including legacy B."""
from collections import Counter
import json
from pathlib import Path
import sys
import catalog187
from matrix197 import packets,cells
from q64_audit import check,read,digest
from review200 import OLD,supplement,PIN

FINAL="a41fd92f53ae61d8319255500497a0d25bc0eee3ff22b9ace07c1a17fb81d3be"
PRIOR="2992410dade3d563a8bfa3b0ebf89fdaad0779a8dd847d3dce4824dbc7200498"


def rates(row):
    a,b=row["frozen"]["correct"]
    x,y=row["diagnostic"]["correct"]
    lost=len(row["frozen"]["lost"])
    return dict(correct_pct=[100*v/row["count"] for v in (a,b)],
                parsed_pct=[100*v/row["count"] for v in row["parsed"]],
                diagnostic_pct=[100*v/row["count"] for v in (x,y)],
                lost=lost,won=b-a+lost,changed=row["count"]-row["exact"])


def inspect(job,report,census):
    check(digest(job/"launch.sha256")==PIN and digest(census)==PRIOR and digest(report)==FINAL,"sources")
    prev=read(census)
    final=read(report)["profiles"]
    old=job.parent.parent/OLD/catalog187.JOB
    mapping=read(job.parent/"tw195-resume.4gXHL2fW/map.json")
    check(catalog187.packet_digest(mapping)==catalog187.EXPECTED,"map")
    out={k:Counter(v) for k,v in prev["totals"].items()}
    for key,p in final.items():
        tail=prev["profiles"][key][1:]
        check(len(tail)==2 and all(r["version"]=="0.2.0" for r in tail)
              and p["indices"][3:]==sum([r["indices"] for r in tail],[])
              and p["receipts"][3:]==sum([r["receipts"] for r in tail],[])
              and p["indices"][:3]==[13,14,17],"wrong build or order")
    for pos,i in enumerate((13,14,17)):
        frames=[]
        scores=[]
        for k in (32,64):
            row=supplement(job,old,mapping,k,i)
            check(row["receipt"]==final[str(k)]["receipts"][pos],"receipt")
            for src,a in ((old,"A"),(job,"B")):
                frames.append(packets(src,k,i,a))
                scores.append(read(src/str(k)/f"part-{i:03d}"/(a+".score.json"))["scored"])
        for key,counts in cells(frames,scores).items():
            out[key].update(counts)
    for k,item in out.items():
        check(item["rows"]==14042==item["same"]+item["different"]+item["unknown"],"coverage")
        if k!="native":
            check(item["changed"]==14042-final[k]["exact"],"streams")
    return dict(rates={k:rates(row) for k,row in final.items()},geometry=out,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
