"""First Q32 target-cache differential on the free S42 ingress and S58 site.

The sealed A has no target-state receipts. Read both new arms without adding
a block override, ordering hint, forced token, graph change or native patch.
No credit for timing, draft memory, unobserved internals or long acceptance.
"""
import argparse
import importlib
from pathlib import Path
import re
import sys
import free59 as v
from free59 import f,check,private,encoded,sha,digest,once

ROOT=Path(__file__).resolve().parent
ORIGINAL={"cache41.py":"e572e0e870abdc602e6533488f53a2949250a0dfb2beaacd98b5d4e2d6b54b0b",
          "cache41_probe.py":"75f8f902f2b410e4d3dd9b4e9c96710861255be822eb72c20750a8bdb789c9cf"}
STAGES={"Aobs":"tw60-c1a","Bobs":"tw60-c1b"}


def materialize(d):
    check(ROOT.parent==d and ROOT==v.ROOT and digest(v.__file__)==
          "96d3ff84f177f0742eb491bcd33b6b035554da3d87c73ff6a56cff01d23eb67d","pinned S59")
    pins={}
    for name,pin in ORIGINAL.items():
        src=v.p.read(d/"tw41-cache.7FXX4Eoi"/name,pin)
        check(src.count(b"65536")==({"cache41.py":1,"cache41_probe.py":5}[name]),"Q64 reader")
        data=src.replace(b"65536",b"32768").replace(b"# Q64 diagnostics only.",b"# Q32 diagnostics only.")
        compile(data,name,"exec")
        once(ROOT/name,data)
        pins[name]=sha(data)
    return pins


def expected(ctx,root,role,port):
    x,files=private(f.expected,__file__=__file__)(ctx,root,role,port)
    x["sources41"]=ctx.cache_files
    return x,files


def configure(helpers,role):
    d=helpers.parent
    pins=materialize(d)
    ctx=v.setup(helpers) if role=="Bobs" else f.setup(helpers,role)
    observer=f.q.render(ctx.prompt)
    check(ctx.rendered["tw_observe.py"]==sha(observer),"incorrect observer")
    extension=v.p.read(ROOT/"cache41_probe.py",pins["cache41_probe.py"])
    joined=observer+b"\n"+extension
    compile(joined,"<observe60>","exec")
    parent=ctx.mp.stage.__globals__["HERE"]
    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return f.NS(read_bytes=lambda:joined)
            return parent/key
    ctx.mp=f.NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.rendered=dict(ctx.rendered,**{"tw_observe.py":sha(joined)})
    ctx.cache_files=pins
    ctx.sources42.update(pins,**{"state60.py":digest(__file__),"free59.py":digest(v.__file__)})
    return ctx


def plan(ctx,role):
    x,_=expected(ctx,Path("/plan")/role,role,1)
    original=f.read(f.HERE/(role+"-plan.json"))
    pins=dict(original["plugins"],**{"tw_observe.py":ctx.rendered["tw_observe.py"]})
    if role=="Bobs":
        check(pins["tw_live.py"]==v.p.OLDLIVE and original["prior"]==ctx.parent_proof,
              "unverified parent")
        pins["tw_live.py"]=v.p.LIVE
    check(x["plugin_hashes"]==pins and x["plugin_env"]==original["env"]
          and x["ingress41"]==original["ingress41"] and x["simultaneous"] is True,
          "entry drift")
    return x


def pair(helpers):
    a,b=[configure(helpers,k) for k in STAGES]
    x,y=[plan(ctx,k) for ctx,k in zip((a,b),STAGES)]
    check(a.env_sha==b.env_sha and a.prompts==b.prompts and x["argv"]==y["argv"]
          and x["plugin_hashes"]["tw_observe.py"]==y["plugin_hashes"]["tw_observe.py"]
          and "--num-gpu-blocks-override" not in x["argv"],"asymmetric controls")
    return dict(zip(STAGES,(a,b))),dict(zip(STAGES,(x,y)))


def reopen(context,owner,role):
    check(owner==owner.resolve(strict=True) and owner.parent==context.scope and
          re.fullmatch(re.escape(STAGES[role])+r"\.[a-zA-Z0-9]{8}",owner.name)
          and (ROOT/(role+".start")).read_bytes()==f.start(context,role,owner),
          "owner or start stamp")
    inventory=ROOT/(role+".evidence")
    once(inventory,f.inventory(owner))
    f.check_list(owner,inventory,full=True)
    view=private(f.observed,expected=expected,c=v.receipt_functions())(context,owner,role)
    check([row["cached"] for row in view.arm["rows"]]==[0]+[16128]*33 and
          sum(step[1] for step in view.arm["steps"])==532480, "S42 APC")
    path=owner/role
    reader=importlib.import_module("cache41")
    check(Path(reader.__file__).resolve()==ROOT/"cache41.py" and reader.LENGTH==32768,
          "cache reader scope")
    results=reader.audit(path,view.arm)
    weights=[]
    if role=="Bobs":
        stats,_,_,_=v.receipt_functions().receipts(path/"q38_weave","measure")
        weights=v.validate_weights(owner,stats)
    return view,results,dict(owner=owner.name,cache=results["summary"],coverage=view.info["coverage"],
                             resident=weights,inventory=digest(inventory),formal=False)


def profile(x,y):
    check(len(x.focus)==len(y.focus)==512,"state coverage")
    return {key:dict(count=len(ids),first=ids[0] if ids else None)
            for key in ("hidden","logits","top","choice","role","prefix","draft")
            for ids in [[i for i,(l,r) in enumerate(zip(x.focus,y.focus),1) if l[key]!=r[key]]]}


def audit(helpers,ctx,role,owner):
    current,data,report=reopen(ctx[role],owner,role)
    _,_,_,prior_a,prior_b,prior_ctx,_,_=v.old.reopen(helpers)
    check(prior_ctx.prompts==ctx[role].prompts and prior_ctx.env_sha==ctx[role].env_sha,
          "input/environment")
    for tag,prev in (("vs_S42_A",prior_a),("vs_S42_B",prior_b)):
        report[tag]=dict(same_layout=prev.arm["layout"]==current.arm["layout"],
                         exact_512=sum(a["ids"]==b["ids"] for a,b in
                            zip(prev.arm["rows"][2:],current.arm["rows"][2:],strict=True)),
                         focus=profile(prev,current))
    local_ok=report["cache"]["prior_depth_exact"]
    if role=="Bobs":
        stamp=f.read(ROOT/"Aobs.start")
        a,left,a_summary=reopen(ctx["Aobs"],owner.parent/stamp["owner"],"Aobs")
        control=f.read(ROOT/"Aobs.json")
        check(all(control[k]==value for k,value in a_summary.items())
              and control["diagnostic_exit"]==0 and (ROOT/"Aobs.exit").read_text().strip()=="0",
              "A was not validated")
        compare=f.compare(a,current)
        gaps=importlib.import_module("cache41").compare(left,data)
        report.update(A=a_summary,cache_comparison=gaps,comparison=compare,focus=profile(a,current))
        local_ok=(local_ok and gaps["exact"] and all(compare["gates"].values())
                  and all(not row["count"] for row in report["focus"].values()))
    report.update(diagnostic_exit=0 if local_ok else 2,timing_authorized=False,
                  numerical_gate_passed=False,full_state_credit=False)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("helpers",type=Path)
    parser.add_argument("role",choices=STAGES,nargs="?")
    parser.add_argument("owner",type=Path,nargs="?")
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner) and (args.action=="plan")==bool(not args.role),
          "arguments")
    helpers=args.helpers.resolve(strict=True)
    contexts,plans=pair(helpers)
    if args.action=="plan":
        print(encoded(plans).decode(),end="")
        return 0
    check((ROOT/"plan.json").read_bytes()==encoded(plans),"plan drift")
    role=args.role
    if args.action=="run":
        ctx=contexts[role]
        owner=ctx.h.owner_dir()
        check(owner.name.startswith(STAGES[role]+"."),"wrong lease")
        if role=="Bobs":
            check((ROOT/"Aobs.exit").read_text().strip()=="0" and
                  f.read(ROOT/"Aobs.json")["diagnostic_exit"]==0,"A required")
        with (ROOT/(role+".start")).open("xb") as out:
            out.write(f.start(ctx,role,owner))
        private(f.base.run,expected=expected)(ctx,role)
        return 0
    result=audit(helpers,contexts,role,args.owner)
    print(encoded(result).decode(),end="")
    return result["diagnostic_exit"]


if __name__=="__main__":
    sys.exit(main())
