from pathlib import Path
import sys,json
import queue202 as q,qualify202,positions176,order174 as o
from audit202 import X,PIN
k=int(sys.argv[1])
q.lease.WINDOWS[q.E.name]=(qualify202.probe.WINDOW,qualify202.probe.CFG)
t=q.score.context(q.D,k);t.unified=True
p=q.runner.client.qualification(t,q.PLAN,q.Q/f"proof{k}.json",q.PROOFS[k])
a,_=q.score.historical(t,"A")
streams=[o.packets(q.D.parent/a["owner"]/"native",k,a["client_sha256"])]
for slot in p["slots"][:4]:
    owner=q.owner(slot["key"])
    item,_=q.runner.inspect(t,p,slot,owner,q.PROOFS[k])
    q.check(item==q.read(X/(slot["key"]+".json")),"binding")
    streams.append(o.packets(owner/("native" if slot["arm"]=="A" else "candidate"),k,item["receipt"]))
matches={}
for i,j in [(0,1),(0,3),(1,3),(2,4),(1,2),(3,4)]:
    change=positions176.changes(streams[i],streams[j])
    matches[f"{i}-{j}"]=dict(matched=change["matched"],firsts=[[r["key"],r["position"]] for r in change["changes"]])
stable=[]
for key in t.h.KEYS[2:]:
    a0,a1,b1,a2,b2=[s["rows"][key]["ids"] for s in streams]
    if a0==a1==a2 and (b1!=a0 or b2!=a0):
        stable.append(dict(key=key,diffs=[o.difference(a0,b1),o.difference(a0,b2)],same_candidate=b1==b2,
                           http_ranks=[s["order"].index(key)+1 for s in streams],
                           end_steps=[s["start"][key]+1 for s in streams]))
print(json.dumps(dict(profile=k,matches=matches,stable=stable),sort_keys=True))
