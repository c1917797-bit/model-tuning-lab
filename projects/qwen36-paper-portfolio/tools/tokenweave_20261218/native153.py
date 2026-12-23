"""One Q64 native control, with the S53 measured request order hypothesis.

A single diagnostic replay, independent native generation at the observed
candidate pool size. Only prompt digests determine the admission sequence.
"""
from pathlib import Path
from types import SimpleNamespace as NS
import json
import sys
import re
import subprocess as sp
from hashlib import sha256

import blocks50 as pool
import observe41 as watch
from observe41 import native, base, check, digest, private
import timeline153 as stream
import wheel150 as release

HERE=Path(__file__).resolve().parent
D=HERE.parent
W=D/"tw38-oracle.PYEzbwtI"
R=D.parent
SHA="6cd56206429ec025efa5e0bdcf72b7a0f867e283ed11c15d8e6a015ac1874cd9"
S53=D/"tw53-timing.IG1UuPCn"
SCOPE=dict(free_pair=False,formal=False,lossless=False,timing_credit=False,
           state_equivalence=False,original_worker_records=False)


def as_args(plan):
    args=list(plan["argv"])
    k=args.index("--port")+1
    check(args[k]==str(plan["port"]),"port")
    args[k]="PORT"
    return args


def actual(root):
    check(root==R/stream.MEASURE,"S53 origin")
    log=(root/"server.stdout").read_text(errors="replace")
    check(set(re.findall(r"NPU KV cache size: ([0-9,]+) tokens, Maximum concurrency for 66,048 tokens",log))
          =={"709,817"} and "Overriding num_gpu_blocks" not in log,"pool log")
    usage=[json.loads(line)["values"]["kv_cache_usage_perc"]
           for line in (root/"capacity.jsonl").read_bytes().splitlines()]
    stats=pool.resolve(usage,pool.TARGET)
    check((stats["blocks"],stats["per_request"])==(892,83),"pool geometry")
    return stats


def source():
    b=R/stream.MEASURE
    tag=b.parent.name
    evidence=S53/(tag+".evidence")
    check(digest(evidence)=="d153f50eccf0d10dfb1f9e3e35d8622b16a04060819c70897027e96d7b9b7608"
          and digest(S53/"http.json")=="2da75282ff6683b0e1eb5d1d29ad7ca14e46cd24a9b44ae13d2786a341070ea0"
          and digest(S53/"verdict.json")=="ddaafb225d31611e73d19bccca6d5feb34279bd87a9b8135042f0775f6133b33"
          and int((S53/"verdict-exit").read_bytes())==2,"S53 receipts")
    sp.run(["sha256sum","--quiet","-c",str(evidence)],cwd=b.parent,check=True)
    entry,files=release.payload(D,64)
    wheel=D/"tw150-plugins.Aw2IJh4X/wheels/q38_weave-0.1-64-py3-none-any.whl"
    check(release.checked(wheel,SHA)==release.wheel(files,64),"release")
    for name in release.MODULES:
        check(digest(R/stream.OBS[0]/"site"/name)==entry["plugin_hashes"][name],"S41 module")
    B,frames,order=stream.read(b)
    A,_,_=stream.read(R/stream.BASE)
    old=stream.compare(A,B)
    check(old["warm"]==2 and old["exact"]==5 and len(frames)==942 and
          old["first"]["request-01"]==1,"baseline")
    return entry,actual(b),A,B,frames,order,old


def prepare():
    entry,capacity,a,b,frames,seq,old=source()
    check(HERE.parent==W.parent and watch.HERE==D/"tw41-cache.7FXX4Eoi" and
          digest(pool.__file__)=="301531a0a5b82e247d6de985e11385dfc98c33145b7859a55089113997d756c4","helper")
    api,cache=watch.load(W)
    ctx,_=api.setup(W)
    check(ctx.length==65536 and ctx.scope==R and base.q64.sha_env(ctx.env)==ctx.env_sha
          ==entry["base_env_sha"],"original deployment")
    nat=native.legacy.nat
    names={k:nat.tw_wave.content(v) for k,v in zip(stream.fc.KEYS,ctx.prompts)}
    for k in stream.fc.KEYS:
        req=stream.fc.read(R/stream.MEASURE/"client"/k/"request.json")
        check(nat.tw_wave.content(req["prompt"])==names[k],"input changed")
    keys=[names[k] for k in stream.fc.KEYS[:2]+seq]
    check(len(set(keys))==34,"membership")
    window=nat.render(keys)
    obs=api.render((D/"tw19wd/tw_observe.py").read_bytes(),ctx.prompt)
    check(sha256(obs).hexdigest()==ctx.rendered["tw_observe.py"],"observer")
    original=ctx.mp.stage.__globals__["HERE"]
    class Site:
        def __truediv__(self,key):
            if key=="tw_wave.py":
                return NS(read_bytes=lambda:window)
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:obs)
            check(key=="tw_capture.py","not native")
            return original/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.keys=keys
    ctx.binding=dict(source=release.SITES[64][0],source_plan=release.SITES[64][1],archive=SHA,
        observer=ctx.rendered["tw_observe.py"],window=sha256(window).hexdigest(),capacity=capacity,
        order_origin="hypothesis from first SSE receipt, no B worker trace",
        order_sha256=sha256("".join(keys).encode()).hexdigest(),replay_role="Aobs")
    mod=NS(**dict(vars(native.z),render=api.render,STACK=watch.parent.STACK))
    launch=private(native.expected,z=mod,__file__=__file__)
    def expected(current,root,role,port):
        plan,tree=launch(current,root,role,port)
        check(role=="Aobs" and as_args(plan)==as_args(entry) and
              not any(v.startswith(pool.OPTION) for v in plan["argv"]),"runtime")
        return dict(plan,argv=plan["argv"]+[pool.OPTION,"892"],sources41=api.pins),tree
    reader=private(native.inspect,z=mod,expected=expected)
    plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
    report=dict(SCOPE,binding=ctx.binding,plugins=plan["plugin_hashes"],env=ctx.env_sha,
        launcher=digest(__file__),original=old,measured_steps=len(frames),override=892)
    return NS(**locals())


def audit(t,owner):
    check(owner.parent==R and owner.resolve(strict=True)==owner
          and owner.name.startswith("tw153-q64."),"owner")
    role=owner/"Aobs"
    arm=t.reader(t.ctx,owner)[0][0]
    check(native.legacy.nat.sequence(arm["layout"],t.keys)==t.keys,"worker order")
    state=t.api.audit(role,arm)["summary"]
    cache=t.cache.audit(role,arm)["summary"]
    cap=pool.evidence(role,True)
    check(all(cap[k]==t.capacity[k] for k in ("blocks","per_request","tokens")) and
          state["committed"]==17408 and cache["prior_depth_exact"] is True,"coverage")
    c,g,keys=stream.read(role,True)
    check(t.seq==keys and all(c[k]["ids"]==v["ids"] for k,v in zip(stream.fc.KEYS,arm["rows"])),"HTTP")
    bc=stream.compare(t.b,c)
    ac=stream.compare(t.a,c)
    return dict(SCOPE,control=owner.name,native_vs_A=ac,B_vs_control=bc,order_exact=True,
        identical_outputs=bc["warm"]==2 and bc["exact"]==32,same_splits=ac["first"]==t.old["first"],
        geometry_exact=g==t.frames,control_steps=len(g),mixed=sum(bool(x[0] and x[2]) for x in g),
        sampled=state["committed"],cache_hashes=cache["hashes"],pool=cap["blocks"],
        reproduced_512=sum(c[k]["ids"]==t.b[k]["ids"] for k in t.old["first"]))


if __name__=="__main__":
    action,*args=sys.argv[1:]
    check(action in ("plan","run","audit") and len(args)==int(action=="audit"),"arguments")
    t=prepare()
    if action=="plan":
        print(json.dumps(t.report,sort_keys=True))
    else:
        check(json.loads((HERE/"plan.json").read_bytes())==t.report,"plan")
        if action=="run":
            private(base.run,expected=t.expected)(t.ctx,"Aobs")
        else:
            result=audit(t,Path(args[0]))
            print(json.dumps(result,sort_keys=True))
            if not (result["identical_outputs"] and result["geometry_exact"] and
                    result["same_splits"] and result["B_vs_control"]["widths"]==32):
                raise SystemExit(2)
