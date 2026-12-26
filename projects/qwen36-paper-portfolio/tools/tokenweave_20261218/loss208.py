"""Audit HTTP token IDs at every frozen regression, without exporting responses."""
from hashlib import sha256
from pathlib import Path
import json
import sys

from matrix197 import packets
from pair186 import audit
from q64_audit import check, digest, read
from review195 import pair

CENSUS="2992410dade3d563a8bfa3b0ebf89fdaad0779a8dd847d3dce4824dbc7200498"


def first_diff(left,right):
    for i,(a,b) in enumerate(zip(left,right),1):
        if a!=b:
            return i
    return None if len(left)==len(right) else min(len(left),len(right))+1


def sample(src,k,i,a,j):
    part=src/str(k)/f"part-{i:03d}"
    card=read(part/(a+".score.json"))
    root=src.parent/card["owner"]/("native" if a=="A" else "candidate")
    frame=packets(src,k,i,a)[j]
    start=frame["first"]
    folder=root/f"batch-{start:05d}"
    packet=read(folder/"HTTP.json")
    check(digest(folder/"RESPONSE.json")==packet["response"] and
          digest(folder/"REQUEST.json")==packet["request"],"changed response")
    pos=j-start
    choice=read(folder/"RESPONSE.json")["choices"][pos]
    tokens=choice["token_ids"]
    r=card["scored"][j-card["spec"]["first_ordinal"]]
    check(choice["index"]==pos and r["ordinal"]==j and len(tokens)==r["length"]
          and sha256(json.dumps(tokens,separators=(",",":")).encode()).hexdigest()==r["ids"]
          and choice["finish_reason"]==r["finish"],"unbound IDs")
    return tokens,dict(profile=k,arm=a,length=len(tokens),finish=r["finish"],correct=r["correct"],
                       missing=r["missing"],last=r["last"],prefill=[t[0] for t in frame["prefill"]],
                       gap=frame["gap"],request=packet["request"])


def inspect(prior,job,census):
    check(digest(census)==CENSUS,"census")
    srcmap=read(job/"map.json")
    output=[]
    checked={}
    for profile,builds in read(census)["profiles"].items():
        k=int(profile)
        for group in builds:
            if group["version"]!="0.2.0":
                continue
            for j in group["frozen"]["lost"]:
                i=20+3*((j-1483-896)//384)
                src=prior if i<=95 else job
                for other in (32,64):
                    if (other,i) in checked:
                        continue
                    part=src/str(other)/f"part-{i:03d}"
                    pin=digest(part/"results.sha256")
                    if i<=95:
                        row=audit(src,other,i,pin)
                    else:
                        row=pair(prior,job,srcmap,other,i,False)
                        check(row==read(job/f"q{other}-{i:03d}.result.json"),"saved")
                    ref=next(x for x in read(census)["profiles"][str(other)] if i in x["indices"])
                    check(pin==ref["receipts"][ref["indices"].index(i)],"source changed")
                    checked[other,i]=row
                check(j in checked[k,i]["frozen_lost"],"lost case")
                a,b,c,d=[sample(src,other,i,arm,j) for other in (k,96-k) for arm in "AB"]
                check(len({x[1]["request"] for x in (a,b,c,d)})==1 and a[1]["correct"]
                      and not b[1]["correct"] and a[0]!=b[0],"inputs")
                output.append(dict(ordinal=j,profile=k,index=i,first_diff=first_diff(a[0],b[0]),
                    other_native_matches_A=a[0]==c[0],other_native_matches_B=b[0]==c[0],
                    other_candidate_matches_B=b[0]==d[0],rows=[t[1] for t in (a,b,c,d)]))
    return dict(census=CENSUS,losses=output,accepted=False)


if __name__=="__main__":
    print(json.dumps(inspect(*map(Path,sys.argv[1:])),sort_keys=True,allow_nan=False))
