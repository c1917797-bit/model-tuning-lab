"""Input order vs free output divergence. First SSE rank is only an observable proxy."""
from pathlib import Path
import json
import sys
import order174 as o
from positions176 import changes
from recipe222 import PINS,check,digest,read


def characterize(a,b):
    detail=changes(a,b)
    delta=detail["first_frame_change"]
    equal={x for x,y in zip(a["order"],b["order"],strict=True) if x==y}
    diff=detail["changes"]
    moved_same=[x for x in diff if x["key"] in equal]
    before=[x for x in diff if delta is None or max(x["native"]["step"],x["candidate"]["step"])<delta]
    check(len(a["order"])==len(b["order"])==len(set(a["order"]))==32 and
          set(a["order"])==set(b["order"]) and len(diff)==32-detail["matched"],"population")
    return dict(first_step_change=delta,changes=len(diff),same_rank=len(equal),
                changes_same_rank=len(moved_same),changes_other_rank=len(diff)-len(moved_same),
                changes_before_geometry=len(before),
                equal_rank_examples=[dict(key=x["key"],position=x["position"],rank=x["http_ranks"][0])
                                     for x in moved_same])


def inspect(e):
    results={}
    for k,pin in PINS.items():
        path=e/"tw202-pairs.byqoKWRE"/f"report{k}.json"
        check(digest(path)==pin,"source")
        report=read(path)
        data=[]
        for pair,reference in zip(report["pairs"],report["free_schedule"],strict=True):
            arms=[]
            for run,role in zip(pair,("native","candidate"),strict=True):
                arms.append(o.packets(e/run["owner"]/role,k,run["client_sha256"]))
            result=characterize(*arms)
            check(result["changes"]+reference["measured_exact"]==32,"changed")
            data.append(result)
        check(len(data)==3,"rounds")
        results[str(k)]=data
    return results


if __name__=="__main__":
    print(json.dumps(inspect(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
