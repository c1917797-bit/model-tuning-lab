"""Symmetric Q32 long-state controls for the exact plugin packaged in S150.

S152 defines the admission permutation. Hash every committed sampling row and
the active target cache writes in independent native and wheel processes.
Only request order reaches the API. No path earns timing or free-run credit.
"""
from pathlib import Path
from types import SimpleNamespace as NS
from hashlib import sha256
import json
import sys
import native152 as prev
from native152 import n,check,private,digest
import state38 as state
import cache41 as cache
import first22_probe as first
import audit_observe as obs

HOME=Path(__file__).resolve().parent
D=HOME.parent
BASE=D/"tw19wd"
N=32768
CACHE={"cache41.py":"e572e0e870abdc602e6533488f53a2949250a0dfb2beaacd98b5d4e2d6b54b0b",
       "cache41_probe.py":"75f8f902f2b410e4d3dd9b4e9c96710861255be822eb72c20750a8bdb789c9cf"}
TAGS={"Aobs":"tw154-statea","Bobs":"tw154-stateb"}
nat=n.s.nat
SCOPE=dict(free_pair=False,formal=False,timing_credit=False,full_model_state=False,
           graph_internals=False,draft_model_state=False,lossless=False)


def sha(raw):
    return sha256(raw).hexdigest()


def sources():
    out={}
    for name,pin in CACHE.items():
        src=(D/"tw41-cache.7FXX4Eoi"/name).read_bytes()
        check(sha(src)==pin and src.count(b"65536")==dict(zip(CACHE,[1,5]))[name],"cache binding")
        src=src.replace(b"65536",b"32768").replace(b"# Q64 diagnostics only.",b"# Q32 diagnostics only.")
        check((HOME/name).read_bytes()==src,"S60 specialization")
        out[name]=sha(src)
    check(Path(cache.__file__)==HOME/"cache41.py" and cache.LENGTH==N and
          digest(state.__file__)=="27a42eda51a97c1485c0bea3d45f8104c5cae670e332d523c0919cf50a976540"
          and digest(first.__file__)==n.s.free.PROBE,"sampler dependencies")
    return out


def render():
    base=(BASE/"tw_observe.py").read_bytes()
    text=first.render(base)
    check(text.startswith(base),"observer")
    # Keep the original generic sampler intact except for the rank-zero measurement.
    for old,new in (
        (b"        out = old(self,logits,spec_decode_metadata)",
         b"        audit154=_snapshot38(self,rows,logits,meta) if rank==0 else None\n        out = old(self,logits,spec_decode_metadata)"),
        (b"rows=rows,results=results)",b'rows=rows,results=results,**({"state38":audit154} if rank==0 else {}))'),
    ):
        check(base.count(old)==1,"sampler injection")
        base=base.replace(old,new)
    ext=text[len((BASE/"tw_observe.py").read_bytes()):]
    check(ext.count(b"65536")==2 and ext.count(b'active=_Context22("first22",default=None)')==1,"first22")
    ext=ext.replace(b'active=_Context22("first22",default=None)',b"active=_state26")
    ext+=b"\n_state26=_Context22('q32state',default=None)\n"+state.EXTRA
    body=base+ext.replace(b"65536",b"32768")+b"\n"+(HOME/"cache41_probe.py").read_bytes()
    compile(body,"<Q32 full sampling and cache>", "exec")
    return body


def setup(role):
    pins=sources()
    ctx,a,b=prev.prepare(D)
    check(digest(D/"tw152-replay.kH7TVtHb/audit.json")==
          "1355bd978efde6327488071d5acec4108248770f4e77ffafa0e148fabf8ce08f","control result")
    window=nat.render(ctx.keys)
    check(sha(window)==ctx.binding["window"] and ctx.binding["order_sha256"]==
          "a196675b82b7cea8aac474e00b24d5be261c50a84e4ff83ae3857d36446a06d6","S152 order")
    if role=="Bobs":
        old=ctx
        ctx=n.free.setup(D/"pressure02",role)
        check(ctx.env_sha==old.env_sha and ctx.prompts==old.prompts,"Q32 environment")
        ctx.keys,ctx.binding=old.keys,old.binding
        n.free.c.bind_prior(ctx,D)
    check(role in TAGS and ctx.length==N and n.base.q64.sha_env(ctx.env)==ctx.env_sha,"scope")
    ctx.binding=dict(ctx.binding,control="Q32-S154-symmetric",sources=pins)
    obs_src=render()
    files={"tw_wave.py":window,"tw_observe.py":obs_src}
    install=D/"tw150-plugins.Aw2IJh4X/site32"
    for name,h in n.free.c.SITE.items():
        if role=="Bobs" or name=="tw_capture.py":
            path=install/name if role=="Bobs" else BASE/name
            check(digest(path)==h,"deployment file")
            files[name]=path.read_bytes()
    class Site:
        def __truediv__(self,key):
            return NS(read_bytes=lambda:files[key])
    # Get the common staging function from the original native S26 transport.
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.rendered={k:sha(v) for k,v in files.items()}
    ctx.pins=pins
    return ctx,b


def expected(ctx,root,role,port):
    get=n.NATIVE.expected if role=="Aobs" else n.free.c.expected
    p,files=private(get,__file__=__file__)(ctx,root,role,port)
    check(p["plugin_hashes"]==ctx.rendered and p["simultaneous"] and
          "--num-gpu-blocks-override" not in p["argv"],"arm")
    return dict(p,sources41=ctx.pins),files


def pair_plan():
    contexts={}
    plans={}
    for role in TAGS:
        ctx,_=setup(role)
        contexts[role]=ctx
        plans[role]=expected(ctx,Path("/plan")/role,role,1)[0]
    a,b=plans.values()
    check(a["argv"]==b["argv"] and a["base_env_sha"]==b["base_env_sha"] and
          a["natural_replay"]==b["natural_replay"] and
          all(b["plugin_hashes"][k]==h for k,h in a["plugin_hashes"].items())
          and set(a["plugin_hashes"])=={"tw_wave.py","tw_observe.py","tw_capture.py"}
          and set(b["plugin_hashes"])==set(n.free.c.SITE)|set(a["plugin_hashes"]),"A/B symmetry")
    return contexts,dict(SCOPE,order=a["natural_replay"]["order_sha256"],files={
        k:v["plugin_hashes"] for k,v in plans.items()},env=a["base_env_sha"],
        launcher=digest(__file__),argv_sha=sha(json.dumps(a["argv"]).encode()))


def sample(root,arm):
    first_bind=private(first._bind,LENGTH=N)
    reader=private(first.audit,LENGTH=N,_bind=first_bind,render=lambda _:render())
    r=reader(root,arm)
    pin=sha(render())
    frames,_,pins=obs.trace(root/"q38_observe",N,pin)
    check(pins==arm["summary"]["trace_sha256"] and
          [row["rows"] for row in frames]==arm["layout"],"sampler")
    # S38 also supports an optional separate Q64 focus record. This control
    # captures every row and has no separate request-specific hook.
    for frame in frames:
        check("state38" in frame and "trace27" not in frame,"S154 payload")
    scores=private(state._scores,LENGTH=N)
    return scores([dict(x,trace27=None) for x in frames],r["records"],arm,pin)


def audit(owner,role):
    ctx,b=setup(role)
    check(owner.parent==D.parent and owner.resolve(strict=True)==owner
          and owner.name.startswith(TAGS[role]+"."),"owner")
    entry=NS(q64=n.base.q64,expected=expected)
    def workers(root,pins,hits,mode):
        check(pins==ctx.rendered and mode=="measure","candidate activation")
        return ctx.inspector.inspect_workers(root,n.free.c.SITE,hits,mode)
    service=NS(closed=obs.svc.closed,inspect_workers=workers)
    arm=private(nat.ordered.audit,read_arm=private(obs.arm,entry=entry,svc=service),
                validate=nat.validation(ctx.keys))(ctx,owner,role)
    check(nat.sequence(arm["layout"],ctx.keys)==ctx.keys and
          [r["cached"] for r in arm["rows"]]==[0]+[16128]*33,"order and APC")
    direct=0
    if role=="Bobs":
        stats,miss=n.free.c.check_direct(owner/role,arm,N,ctx.prior,ctx.covered)
        check(not miss and not stats["unverified_shape_layer_count"] and
              stats["direct_calls"]>0,"S26 coverage")
        direct=stats["direct_calls"]
    samples=sample(owner/role,arm)
    writes=cache.audit(owner/role,arm)
    same=sum(row["ids"]==b[k] for k,row in zip(obs.fc.KEYS[2:],arm["rows"][2:],strict=True))
    return dict(owner=owner.name,sample=samples,cache=writes,direct=direct,same=same)


def summary(x):
    return dict(SCOPE,owner=x["owner"],same_as_S26=x["same"],direct=x["direct"],
                sample=x["sample"]["summary"],cache=x["cache"]["summary"])


def compare(a,b):
    s=state.compare(a["sample"],b["sample"])
    c=cache.compare(a["cache"],b["cache"])
    ok=bool(s["ordered_exact"] and s["comparable_committed"]==s["committed"]==17408
            and s["committed_exact"] and s["bonus_exact"] and c["exact"] and
            a["same"]==b["same"]==32 and not a["direct"] and b["direct"]>0)
    return dict(SCOPE,sample=s,cache=c,same_as_S26=[a["same"],b["same"]],
                same_order_observed_state_pass=ok)


if __name__=="__main__":
    action,*args=sys.argv[1:]
    contexts,report=pair_plan()
    if action=="plan":
        print(json.dumps(report,sort_keys=True))
    else:
        check(json.loads((HOME/"plan.json").read_bytes())==report,"launch drift")
        if action=="run":
            role,=args
            private(n.base.run,expected=expected)(contexts[role],role)
        elif action=="audit":
            role,owner=args
            print(json.dumps(summary(audit(Path(owner),role)),sort_keys=True))
        else:
            check(action=="compare" and len(args)==2,"command")
            result=compare(*[audit(Path(p),role) for role,p in zip(TAGS,args)])
            print(json.dumps(result,sort_keys=True))
            if not result["same_order_observed_state_pass"]:
                raise SystemExit(2)
