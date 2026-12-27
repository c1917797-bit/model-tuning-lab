"""Read the three original S206 native closures using their own software."""
import json
from pathlib import Path
import queue202 as q
from queue202 import runner,score,check,read,digest


def inspect():
    check(Path.cwd()==q.HERE and q.HERE.name=="tw202-pairs.byqoKWRE","reference directory")
    q.guard("8f10598920f0bf346cca573f34c2b9045620d8bc29028e54df3954c8d74b9a24")
    report=q.HERE/"report64.json"
    check(digest(report)==read(q.HERE/"terminal.json")["reports"][1]==
          "6010c1af44e6a98e7e42869cda0d5c3e43b3253bbbd03aa0a824f6883e3c5f6c","reference pin")
    t=score.context(q.D,64)
    t.unified=True
    p=q.PROOFS[64]
    plan=runner.client.qualification(t,q.PLAN,q.Q/"proof64.json",p)
    rows=[]
    for i,(slot,pair) in enumerate(zip(plan["slots"][::2],read(report)["pairs"],strict=True),1):
        a,_=runner.inspect(t,plan,slot,q.owner(slot["key"]),p)
        check(a==pair[0] and a["arm"]=="A" and a["round"]==i and a["eligible"]
              and not a["diagnostic"] and a["wheel"] is None,"reference arm")
        rows.append(a)
    return rows


if __name__=="__main__":
    print(json.dumps(inspect(),sort_keys=True,allow_nan=False))
