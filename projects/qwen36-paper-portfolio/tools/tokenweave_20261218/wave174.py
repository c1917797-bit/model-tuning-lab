"""Compare the released wheel with both sources on each matched S170 pilot wave."""
import json
from pathlib import Path
import sys

from drift172 import trace,compare,difference
from read170 import manifest,require,digest,JOB,KEY
from q64_audit import check_list,closed,read


def classify(a,b,c):
    # Shifted counts cannot prove a particular row changed membership.
    x,y,z=a[0],b[0],c[0]
    start=x["first"]
    native=compare(start,a,c)
    legacy=compare(start,b,c)
    def split(row):
        return [s[0] for s in row["prefill"]]
    result=dict(first=start,groups=[split(r) for r in (x,y,z)],
                count=x["size"],direct=z["mixed_direct_calls"],
                eligible=z["projection_eligible"],steps=[r["steps"] for r in (x,y,z)])
    for name,p in (("vs_native",native),("vs_old",legacy)):
        result[name]=dict(same_prefill=p["same_prefill"],geometry_first=p["first_step_difference"],
                          different=p["differences"])
    verdict=dict(both=0,native_only=0,old_only=0,neither=0)
    for left,right,test in zip(a[1],b[1],c[1],strict=True):
        if left==test==right:
            verdict["both"]+=1
        elif left==test:
            verdict["native_only"]+=1
        elif right==test:
            verdict["old_only"]+=1
        else:
            verdict["neither"]+=1
    result.update(matches=verdict)
    return result


def compare_pilot(base,k,pilot):
    require(base.name==JOB and digest(base/"launch.sha256")==KEY and k in (32,64),"job")
    root=base/str(k)/"part-013"
    receipt=read(pilot)
    new=base.parent/receipt["owner"]
    require(new.resolve(strict=True)==new and new.parent==base.parent and
            new.name.startswith(f"tw173-q{k}-") and receipt["diagnostic_only"] and
            receipt["wheel"]=="044e89aa4dc2560a439ba56ce3a42407fe512e59d096008b9c1d5e8c37f1792f" and
            receipt["versus_native"]["profile"]==k and receipt["versus_native"]["count"]==128
            and digest(new/"candidate.sha256")==receipt["candidate"] and
            digest(new/"SHA256SUMS")==receipt["manifest"] and
            digest(new/"candidate/ENTRY_PLAN.json")==receipt["entry"],"pilot")
    closed(new)
    check_list(new,new/"candidate.sha256",full=False)
    names=[read(root/(arm+".score.json"))["owner"] for arm in "AB"]
    require(manifest(root,names)==receipt["reference"],"baseline receipt")
    for x in names:
        check_list(base.parent/x,root/(x+".evidence"),full=True)
    records=[trace(path,4,j!=0) for j,path in enumerate(
        (base.parent/names[0]/"native",base.parent/names[1]/"candidate",new/"candidate"))]
    waves=[classify(*items) for items in zip(*records,strict=True)]
    require([w["first"] for w in waves]==[1483,1515,1547,1579] and
            [i for w in waves for i,pos in w["vs_native"]["different"]]==receipt["versus_native"]["different_ids"]
            and [i for w in waves for i,pos in w["vs_old"]["different"]]==receipt["changed_ids_vs_old"]
            and sum(w["direct"] for w in waves)==receipt["proof"]["direct_calls"],"unaligned evidence")
    return dict(pilot=digest(pilot),profile=k,waves=waves,formal=False,lossless=False)


if __name__=="__main__":
    base,k,pilot=sys.argv[1:]
    print(json.dumps(compare_pilot(Path(base),int(k),Path(pilot)),sort_keys=True,allow_nan=False))
