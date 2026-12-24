"""Bind unified Q38 Weave to the existing six-arm performance protocol.

The standalone command is offline. It cannot issue eligibility or reserve devices.
"""
from pathlib import Path
import importlib.metadata
import json
import os
import sys

import stage160 as original
import plan160 as p
from plan160 import score, check, digest, tag
import ranks173
import long174

WHEEL=long174.WHEEL


def site(t):
    return t.d/"tw171-wheel.YYxI0pgH/site"


def wheel(t):
    return site(t).parent/"q38_weave-0.2.0-py3-none-any.whl"


def files(t):
    folder=site(t)
    hashes=long174.payload(folder)
    dist,=importlib.metadata.distributions(path=[str(folder)])
    ep,=dist.entry_points
    check(dist.metadata["Name"]=="q38-weave" and dist.version=="0.2.0"
          and (ep.group,ep.name,ep.value)==("vllm.general_plugins","q38_weave","q38_weave:register"),
          "unified hook")
    names={f"q38_weave/{n}.py" for n in
           ("__init__","tw_live","tw_capture","tw_stream","tw_lean","vtc22","pack38")}
    names.update("q38_weave-0.2.0.dist-info/"+x for x in ("entry_points.txt","METADATA"))
    check(set(hashes)==names,"installed payload")
    return hashes


def overlay(t,root):
    check(t.env["VLLM_PLUGINS"]==t.h.BASE and "q38_weave" not in t.h.BASE
          and not {"PYTHONPATH","Q38_WEAVE_MODE","Q38_WEAVE_DIR"}.intersection(t.env),"stock")
    return dict(VLLM_PLUGINS=t.h.BASE+",q38_weave",PYTHONPATH=str(site(t)),
                Q38_WEAVE_MODE="measure",Q38_WEAVE_DIR=str(root/"q38_weave"))


def slot(t,common,i,arm):
    s=p.slot(t,common,i,arm)
    if arm=="B":
        s.update(wheel=t.wire.ref3(wheel(t)),plugins=files(t),
                 plugin_env=overlay(t,Path("{owner}/candidate")))
        check(s["wheel"]["sha256"]==WHEEL,"wheel changed")
    return s


def convert(t,plan):
    # The archived manifest stays immutable, including legacy history and runtime checks.
    old=plan["slots"]
    p.validate(t,old,plan["common"])
    rows=[slot(t,plan["common"],i,a) for i in (1,2,3) for a in "AB"]
    for a,b in zip(old,rows,strict=True):
        check((a==b if a["arm"]=="A" else dict(a,**{x:b[x] for x in
              ("wheel","plugins","plugin_env")})==b),"round drift")
    return dict(plan,slots=rows,release=WHEEL,parent_plan=original.BIND[t.k],
                schema="q38.paired.plan/v2")


def verify_stage(t,root,arm,env):
    if arm=="A":
        return original.verify_stage(t,root,arm,env)
    check(arm=="B" and root.name=="candidate" and not (root/"site").exists() and
          (root/"q38_weave").resolve(strict=True)==root/"q38_weave" and
          env==dict(t.env,**overlay(t,root)),"unified delta")
    return len(files(t))


def materialize(t,plan,item,owner,port):
    arm=item["arm"]
    check(type(port) is int and 0<port<65536 and owner.resolve(strict=True)==owner
          and plan["release"]==WHEEL and item in plan["slots"]
          and item==slot(t,plan["common"],item["round"],arm),"round")
    if arm=="A":
        return original.materialize(t,plan,item,owner,port)
    root=owner/"candidate"
    root.mkdir(mode=0o700)
    (root/"q38_weave").mkdir(mode=0o700)
    args=plan["runtime"]["common_server"]["argv_template"].copy()
    args[args.index("--port")+1]=str(port)
    check(p.profile(args,t.k)==plan["runtime"]["common_server"],"argv")
    env=dict(t.env,**overlay(t,root))
    return root,args,env,verify_stage(t,root,arm,env)


def takeover(t,root,hits,steps):
    proof=ranks173.workers(root,t.k,files(t),mode="measure")
    check(hits and proof["projection_rows"]==hits[:1] and proof["direct_calls"]>0
          and proof["mixed_events"]==steps["mixed_steps"]
          and proof["resident"]==(692 if t.k==64 else 0)
          and proof["input_checks"]==proof["output_checks"]==0,"measure takeover")
    return proof["direct_calls"],proof["resident"]


def dry(t,folder,out):
    import run162 as runner
    check(t.unified is True,"release")
    plan=convert(t,original.bound(t,folder))
    pins=original.requests(t)
    check(pins==plan["request"]["request_hashes"],"historical requests")
    out.mkdir(mode=0o700)
    p.save(out/"plan.json",plan)
    rows=[]
    for j,item in enumerate(plan["slots"]):
        owner=out/item["key"]
        owner.mkdir(mode=0o700)
        port=13000+j
        root,args,env,count=materialize(t,plan,item,owner,port)
        # Render the same entry as the CLI; never manufacture a qualification.
        rec,expected=runner.entry(t,plan,item,owner,port,None)
        check(rec["plan"]==tag(plan) and rec["argv"]==args and expected==env
              and rec["qualification"] is None and rec["profiling"] is False
              and count==(0 if j%2==0 else 9),"entry")
        changes=sorted(x for x in t.env.keys()|env.keys() if t.env.get(x)!=env.get(x))
        check(changes==sorted(item["plugin_env"]),"delta")
        rows.append(dict(key=item["key"],files=count,server=tag(p.profile(args,t.k)),changes=changes))
    check(len({x["server"] for x in rows})==1,"server drift")
    return dict(profile=t.k,plan=tag(plan),common=plan["common"],wheel=WHEEL,
                requests=tag(pins),checked=len(pins),rounds=rows,
                eligible=False,formal_pairs=0,service_started=False)


if __name__=="__main__":
    d,k,folder,out=sys.argv[1:]
    os.umask(0o077)
    t=score.context(Path(d).resolve(strict=True),int(k))
    t.unified=True
    print(json.dumps(dry(t,Path(folder),Path(out)),sort_keys=True,allow_nan=False))
