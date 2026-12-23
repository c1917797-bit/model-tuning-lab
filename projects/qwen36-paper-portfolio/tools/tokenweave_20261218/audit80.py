"""S80. Recompute the paired screen of one closed single-rank owner."""
import json
from math import isfinite
from pathlib import Path
import sys
import piece80 as p


def check_run(doc,folder,rank,pin):
    frames=p.dataset(folder,pin,rank)
    p.need(doc["plan"]==p.PLAN and doc["events"]==pin and doc["rank"]==rank
           and doc["physical"]==rank+2 and doc["formal"] is doc["numerical_gate_passed"] is False
           and len(doc["cases"])==len(frames),"rank or plan")
    summary=[]
    for case,(row,paths) in zip(doc["cases"],frames):
        p.need(all(case[k]==row[k] for k in ("step","group","occurrence"))
               and case["rows"]==paths[0][1]["cu"][-1]
               and case["frames"]==[x.name for x,_ in paths]
               and case["native"]==[[True,True]]*4
               and isfinite(case["capture_us"]) and case["capture_us"]>0
               and type(case["extra_bytes"]) is int,"capture path or ABI")
        stats=p.summarize(case["blocks"])
        correct=(case["warm_ok"] is True and case["unchanged"] is True and stats["unequal"]==0)
        p.need(stats==case["summary"] and case["exact"] is correct,"case verdict")
        summary.append({k:v for k,v in case.items() if k not in ("blocks","native","frames")})
    p.need(doc["exact"] is all(x["exact"] for x in summary),"owner verdict")
    return dict(cases=summary,rank=rank,physical=rank+2,exact=doc["exact"],
                torch=doc["torch"],torch_npu=doc["torch_npu"],formal=False)


if __name__=="__main__":
    path,folder,rank,pin=sys.argv[1:]
    result=check_run(json.loads(p.read(Path(path))),Path(folder),int(rank),pin)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
