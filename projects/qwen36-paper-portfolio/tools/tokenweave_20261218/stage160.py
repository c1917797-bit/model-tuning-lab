"""Audit isolated plugin staging and both frozen client payloads. No service is started."""
from pathlib import Path
from hashlib import sha256
import importlib.metadata
import json
import os
import sys
import zipfile

import plan160 as p
from plan160 import score, check, digest, read

BIND={32:"5e23576fa35365c7e9a3ebd47611a8a6343e175ba63e8c5051fd14eb94d18894",
      64:"fa5bd45d0829b42f96e0e72292f5082921b3168f00a6323749d5ae4e9a30fb92"}

def bound(t,folder):
    f=folder/str(t.k)/"plan.json"
    check(f.resolve(strict=True)==f and digest(f)==BIND[t.k],"plan")
    plan=read(f)
    runtime=folder/str(t.k)/"runtime.json"
    check(t.wire.runtime_identity(runtime)==plan["runtime"],"unmatched runtime")
    weight=plan["runtime"]["weight_check"]
    check(p.create(t,t.wire.verify_ref(weight),weight["sha256"])==plan,"binding")
    return plan

def stage(t,root,arm):
    check(arm in ("A","B") and root.name==("native" if arm=="A" else "candidate"),"role")
    root.mkdir(mode=0o700)
    if arm=="A":
        return {}
    wheel=t.wire.verify_ref(t.wire.ref3(p.wheel(t)))
    check(digest(wheel)==score.WHEELS[t.k],"wheel")
    with zipfile.ZipFile(wheel) as z:
        names=z.namelist()
        check(len(names)==len(set(names)) and set(names)==set(t.files)|{score.release.INFO+"RECORD",score.release.INFO+"WHEEL"},
              "wheel inventory")
        for name,value in t.files.items():
            dest=root/"site"/name
            check(name in score.release.MODULES or name in (score.release.INFO+"METADATA",
                  score.release.INFO+"entry_points.txt"),"unexpected wheel path")
            check(z.read(name)==value,"payload")
            dest.parent.mkdir(mode=0o700,parents=True,exist_ok=True)
            with dest.open("xb") as f:
                f.write(value)
    (root/"q38_weave").mkdir(mode=0o700)
    return score.deploy.additions(t,root)

def verify_stage(t,root,arm,env):
    if arm=="A":
        check(env==t.env and not any((root/name).exists() for name in
             ("site","q38_weave","q38_resident38")),"native")
        return 0
    check(arm=="B" and env==dict(t.env,**score.deploy.additions(t,root)),"plugin delta")
    score.q.check_site(root,{Path("site")/n:sha256(buf).hexdigest() for n,buf in t.files.items()})
    dist,=importlib.metadata.distributions(path=[str(root/"site")])
    ep,=dist.entry_points
    check(dist.metadata["Name"]=="q38_weave" and dist.version=="0.1" and
          (ep.group,ep.name,ep.value)==("vllm.general_plugins","q38_weave","tw_live:register"),"hook")
    return len(t.files)

def materialize(t,plan,slot,owner,port):
    arm=slot["arm"]
    check(type(port) is int and 0<port<65536 and owner.resolve(strict=True)==owner
          and slot==p.slot(t,plan["common"],slot["round"],arm),"round")
    root=owner/("native" if arm=="A" else "candidate")
    args=plan["runtime"]["common_server"]["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    check(p.profile(args,t.k)==plan["runtime"]["common_server"],"server")
    added=stage(t,root,arm)
    check(added=={k:v.replace("{owner}",str(owner)) for k,v in slot["plugin_env"].items()},
          "environment overlay")
    env=dict(t.env,**added)
    count=verify_stage(t,root,arm,env)
    return root,args,env,count

def requests(t):
    old=[]
    for owner,role in [(score.A[t.k],"native"),(score.release.SITES[t.k][0],"candidate")]:
        prior=t.d.parent/owner/role/"client"
        old.append(prior)
    hashes=[]
    for key,prompt in zip(t.h.KEYS,t.prompts,strict=True):
        payload=t.wire.canonical(t.wire.request_body(t.h.ALIAS,prompt))
        check(all((r/key/"request.json").read_bytes()==payload for r in old),"historical request")
        hashes.append(sha256(payload).hexdigest())
    check(len(set(hashes))==34,"distinct requests")
    return hashes

def dry(t,folder,out):
    plan=bound(t,folder)
    hashes=requests(t)
    out.mkdir(mode=0o700)
    rows=[]
    for j,slot in enumerate(plan["slots"]):
        owner=out/slot["key"]
        owner.mkdir(mode=0o700)
        root,args,env,n=materialize(t,plan,slot,owner,10000+j)
        check(n==(0 if j%2==0 else 7),"stage")
        check({k for k in env.keys()|t.env.keys() if env.get(k)!=t.env.get(k)}
              ==set(slot["plugin_env"]),"extra changes")
        rows.append(dict(key=slot["key"],files=n,server=p.tag(p.profile(args,t.k)),
                         additions=sorted(slot["plugin_env"])))
    check(len({x["server"] for x in rows})==1,"server drift")
    return dict(plan=BIND[t.k],profile=t.k,requests=p.tag(hashes),matched_per_arm=len(hashes),
                rounds=rows,formal_pairs=0,measurement_started=False,service_started=False)

if __name__=="__main__":
    d,k,folder,out=sys.argv[1:]
    os.umask(0o077)
    t=score.context(Path(d).resolve(strict=True),int(k))
    print(json.dumps(dry(t,Path(folder),Path(out)),sort_keys=True,allow_nan=False))
