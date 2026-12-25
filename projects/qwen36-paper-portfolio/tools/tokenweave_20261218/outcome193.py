"""Audit HTTP outcomes independently of the S193 intake-activity requirement.

This cannot validate activity and is not an alternate pass path.
"""
from contextlib import ExitStack
from pathlib import Path
import json
import sys
from unittest.mock import patch

stage=Path(sys.argv[1]).resolve(strict=True)
key=sys.argv[2]
sys.path.insert(0,str(stage))
import trial193 as t
from trial193 import q,s,u,r,batch,need

k=64
part=t.JOB/"64/part-026"
need(stage==t.HERE and stage.parent==r.N and Path.cwd()==r.HOME[k],"layout")
t.sp.run([sys.executable,"-B",str(stage/"trial193.py"),"check",key,str(k)],
         check=True,stdout=t.sp.DEVNULL,timeout=140)
name="tw193-q64-"+stage.name.split(".")[-1].lower()
owner,=r.N.glob(name+".*")
root=owner/"candidate"
need(not (root/"burst.jsonl").exists(),"use normal audit for active trials")
with ExitStack() as stack:
    bundle,full=batch.setup(stack,k,26)
    data=(*full[:5],dict(full[5],count=128,parts=full[5]["parts"][:1]),full[6][:128],26)
    for obj,attr,fn in [(u,"entry",t.entry),(u,"tag",lambda _:name),
                        (s.audit173.ranks173,"workers",s.measure)]:
        stack.enter_context(patch.object(obj,attr,fn))
    candidate=t.geometry(root)
    refs=[q.read(part/(arm+".score.json")) for arm in "AB"]
    geometry=[]
    for ref,folder in zip(refs,("native","candidate"),strict=True):
        source=t.geometry(r.N/ref["owner"]/folder)[:4]
        need(len(candidate)==4 and all(x["request"]==y["request"] for x,y in
             zip(candidate,source,strict=True)),"payload")
        geometry.append([a==b for a,b in zip(candidate,source,strict=True)])
    run=s.audit173.audit(bundle,data,k,owner,key)
    outcomes=[]
    for ref in refs:
        pairs=list(zip(ref["scored"][:128],run["scored"],strict=True))
        need(len(pairs)==128 and all(x["ordinal"]==y["ordinal"] for x,y in pairs),"order")
        outcomes.append(dict(exact=sum(x["ids"]==y["ids"] for x,y in pairs),
             different=[x["ordinal"] for x,y in pairs if x["ids"]!=y["ids"]],
             all_fields=sum(x==y for x,y in pairs)))
    print(json.dumps(dict(owner=owner.name,launch=key,manifest=bundle.q.digest(owner/"candidate.sha256"),
        reference=t.PINS[k],profile=k,proof=run["proof"],tokens=run["tokens"],shapes_AB=geometry,
        versus_AB=outcomes,formal=False,lossless=False,activity_verified=False),sort_keys=True))
