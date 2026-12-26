"""Cross-check one sealed free-schedule pair without changing the formal report."""
from pathlib import Path
import json
import sys
import queue202 as q
import qualify202
import positions176
import order174 as o
from audit202 import X,PIN


def audit(k,r):
    q.check(k in (32,64) and r in (1,2,3) and q.digest(X/"launch.sha256")==PIN,"binding")
    q.lease.WINDOWS[q.E.name]=(qualify202.probe.WINDOW,qualify202.probe.CFG)
    t=q.score.context(q.D,k)
    t.unified=True
    p=q.runner.client.qualification(t,q.PLAN,q.Q/f"proof{k}.json",q.PROOFS[k])
    a,_=q.score.historical(t,"A")
    prior=o.packets(q.D.parent/a["owner"]/"native",k,a["client_sha256"])
    arms=[]
    packets=[]
    raw=[]
    for slot in p["slots"][2*r-2:2*r]:
        key=slot["key"]
        owner=q.owner(key)
        item,data=q.runner.inspect(t,p,slot,owner,q.PROOFS[k])
        q.check(item==q.read(X/(key+".json")) and item["round"]==r,"sealed arm")
        arms.append(item)
        role="native" if slot["arm"]=="A" else "candidate"
        packets.append(o.packets(owner/role,k,item["receipt"]))
        raw.append(data)
    left,right=arms
    q.check(left["warm_apc"]==right["warm_apc"] and left["inputs"]==right["inputs"]
            and left["argv"]==right["argv"] and left["base_env"]==right["base_env"]
            and left["arm"]=="A" and right["arm"]=="B" and right["direct_calls"]>0,"conditions")
    ab=positions176.changes(*packets)
    aa=positions176.changes(prior,packets[0])
    q.check(q.score.qa.compare_streams(t.h.KEYS,*raw)["measured_exact"]==ab["matched"],"free IDs")
    diff=q.score.qa.changes(left["metrics"],right["metrics"])
    stable=sorted({x["key"] for x in ab["changes"]}-{x["key"] for x in aa["changes"]})
    return dict(profile=k,round=r,arms=arms,changes=diff,free=ab,prior_native=aa,
                stable_two_native_changed=stable,prior_owner=a["owner"],timing_only=True)


if __name__=="__main__":
    print(json.dumps(audit(*map(int,sys.argv[1:])),sort_keys=True,allow_nan=False))
