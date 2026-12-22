"""Critical-path bounds for future periods, using actual four-rank log intervals.

These are fixed-duration sensitivity estimates. No free schedule, model or
speedup inference. The inputs are from one Q32 diagnostic, never Q64.
"""
import json
from pathlib import Path
from statistics import mean
import sys
import critical33 as c


def bounds(d):
    # Re-validate all rank clocks and dependency order with the unmodified reader.
    base=c.run(d)
    f="tw29-cyclec32-audit.json"
    rec=json.loads(c.read(d/"tw19wd"/f,c.PINS[f]))
    root=d.parent/rec["owner"]/"Bobs"/"q38_overlap29"
    logs=[json.loads(c.read(root/f"rank-{i}.json",sha))["frames"]
          for i,sha in enumerate(rec["extra"]["probe"]["rank_sha256"])]
    def saved(compute,communication):
        def advance(e):
            return c.restore_path(e,lambda op,t,second: t*compute,communication)
        return mean(x["whole"]-max(row[i]["ms"]["done"]-row[i]["ms"]["2/begin"]-
                                   advance(row[i]["ms"]) for row in logs)
                    for i,x in enumerate(base["rows"]))
    c.check(abs(saved(0,0))<1e-5 and abs(saved(.3,.3)-base["conditional_savings_ms"]["joint_30"])<1e-5,
            "period boundaries do not match")
    grid=(0,5,10,20,30,40,50,100)
    comm={str(k):saved(0,k/100) for k in grid}
    joint={str(k):saved(k/100,k/100) for k in grid}
    c.check(0<=comm["100"]<=base["means"]["wait_sum"]+.005,"wait accounting")
    lo,hi=0.,1.
    for i in range(32):
        mid=(lo+hi)/2
        if saved(mid,mid)<base["goal_ms"]:
            lo=mid
        else:
            hi=mid
    c.check(saved(lo,lo)<base["goal_ms"]<=saved(hi,hi),"target not bracketed")
    return dict(cycle=base["owner"],comm_only_ms=comm,joint_ms=joint,
                q32_required_ms=base["goal_ms"],joint_fraction=hi,formal=False,
                scope="Q32, all six communications with AddNorm and fixed other durations")


if __name__=="__main__":
    print(json.dumps(bounds(Path(sys.argv[1])),sort_keys=True,allow_nan=False))
