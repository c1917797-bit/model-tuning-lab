"""Q64 first-output observation. Unsorted requests, no wave hook, no forced decoding."""
import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import audit_observe as obs
import audit_wave_depth as depth
import first22_probe as first
import wave22 as wave
from wave_depth_entry import private, base, TW
from q64_audit import digest, read, check

HERE=Path(__file__).resolve().parent
PROBE="93e7f6715fffa2f9b12f6fb1298ecfd0944f1bf39c045294e08ea111c5717696"
RENDER="a9732a6d4e54e5f8960514f50d76eefd32bf8b3a9c5abf8aa27c5b11686274b7"


class Sources:
    def __init__(self,folder):
        self.folder=folder
        check(digest(first.__file__)==PROBE,"probe changed")
        self.body=first.render((HERE/"tw_observe.py").read_bytes())
        check(hashlib.sha256(self.body).hexdigest()==RENDER,"observer render drift")

    def __truediv__(self,key):
        if key=="tw_observe.py":
            return SimpleNamespace(read_bytes=lambda:self.body)
        check(key in TW,"unexpected dependency")
        return self.folder/key


def spec(role,length):
    check(length==65536,"Q64")
    result=base.spec(role,length)
    if role=="Bobs":
        result["plugins"][-1]["files"].append("tw_lean.py")
    return result


def setup(helpers,frozen):
    ctx=base.setup(helpers,65536,frozen)
    wave.bind(ctx,helpers,frozen)
    ctx.mp=SimpleNamespace(stage=private(ctx.mp.stage,HERE=Sources(ctx.variant)))
    return ctx


def expected(ctx,root,role,port):
    artifact={k:ctx.variant_pins[k] for k in TW}
    render=private(base.expected,spec=spec,SOURCES=artifact,__file__=__file__)
    plan,files=render(ctx,root,role,port)
    pins={"tw_observe.py":RENDER,"tw_capture.py":artifact["tw_capture.py"]}
    if role=="Bobs":
        pins.update(artifact)
    check(plan["plugin_hashes"]==pins and "Q38_WAVE" not in plan["plugin_env"]
          and plan["plugin_env"]["Q38_OBSERVE_LENGTH"]=="65536","private arm binding")
    plan.update(first_probe=PROBE,free_admission=True,prior_boundary=ctx.proof)
    return plan,files


run=private(base.run,expected=expected)


def inspect(ctx,owner,role):
    # Reuse the full original SSE and worker verifier. The diagnostic module
    # lives in the same site directory but is not a projection implementation.
    def workers(root,pins,hits,mode):
        check(mode=="measure" and pins["tw_observe.py"]==RENDER and set(pins)==set(TW)|{"tw_observe.py"},
              "Bobs plugin inventory")
        subset={k:pins[k] for k in TW}
        check(all(ctx.variant_pins[k]==v for k,v in subset.items()),"projection source drift")
        return depth.implementation(ctx).inspect_workers(root,subset,hits,mode)

    svc=SimpleNamespace(inspect_workers=workers,closed=obs.svc.closed)
    entry=SimpleNamespace(q64=base.q64,expected=expected,VARIANT=wave.MANIFEST)
    read_arm=private(obs.arm,entry=entry,svc=svc)
    full=private(depth.audit,entry=entry,bind_arm=lambda ctx:read_arm)
    arm=full(ctx,owner,role)
    detail=first.audit(owner/role,arm)
    return arm,detail


def compare(ctx,owner,other):
    a,x=inspect(ctx,owner,"Aobs")
    result=dict(Aobs=a["summary"],trace_sha256=x["trace_sha256"],free_admission=True,
                formal_performance=False,numerical_gate_passed=False,causal=False,
                prior_boundary=ctx.proof)
    if other is not None:
        b,y=inspect(ctx,other,"Bobs")
        complete=obs.comparison(a,b,True)
        start=first.compare(x,y)
        missing=sorted(set(b["summary"]["geometry"]["eligible_rows"])-set(ctx.proof["selected_rows"]))
        changed={k for k,v in complete["differences"].items() if v["first_difference"]==1}
        check(set(start["first_mismatch_keys"])==changed and
              len(changed)==len(start["first_mismatch_keys"])==complete["first_token_differences"],
              "first choice and SSE disagree")
        result.update(Bobs=b["summary"],full=complete,initial=start,uncovered_rows=missing)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("role",choices=("Aobs","Bobs"))
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--frozen",required=True,type=Path)
    parser.add_argument("--control",type=Path)
    parser.add_argument("--owner",type=Path)
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner) and (args.role=="Bobs")==bool(args.control),
          "owner or control argument")
    ctx=setup(args.helpers.resolve(strict=True),args.frozen.resolve(strict=True))
    control=args.control.resolve(strict=True) if args.control else None
    if args.action=="audit":
        owner=args.owner.resolve(strict=True)
        result=compare(ctx,control or owner,owner if control else None)
    else:
        if control:
            inspect(ctx,control,"Aobs")
        if args.action=="run":
            run(ctx,args.role)
            return
        plan,_=expected(ctx,Path("/plan")/args.role,args.role,1)
        check(base.q64.sha_env(ctx.env)==ctx.env_sha,"base env")
        result=dict(plan_only=True,role=args.role,free_admission=True,verified=ctx.proof,
                    files=plan["plugin_hashes"],env=plan["plugin_env"])
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if "full" in result and (result["uncovered_rows"] or result["full"]["measured_exact"]!=32
                             or result["full"]["warm_exact"]!=2):
        raise SystemExit(2)


if __name__=="__main__":
    main()
