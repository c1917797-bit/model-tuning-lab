"""Replay the accepted Q32 service-admission control against a new lean B only.

Never start a repeated A here. Both arms include the queue and sampler diagnostics.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import audit_wave as base
import audit_wave_depth as depth
import wave_depth_entry as parent
from q64_audit import check, digest, read

HERE = Path(__file__).resolve().parent
A_OWNER = "tw19-wa.fpq2QLkd"
A_REPORT = "07938aecc65ec56343155d596c229580990505ccbeb8897d97aff4b1ee0cf882"
V_OWNER = "tw19-dv32.bL0pfovu"
V_REPORT = "e84fd3f818b31498c087ba18209adc81b6a4d007d1e5ac7e74a1eeffe9f8d773"


def spec(role,length):
    check(length==32768 and role=="Bobs","this adapter is only for Q32 B")
    for name,pin in parent.CONTROL.items():
        check(digest(HERE/name)==pin,"common admission implementation drift")
    result = parent.wave.spec(role,length)
    result["plugins"][-1]["files"].append("tw_lean.py")
    return result


def setup(helpers):
    ctx = parent.base.setup(helpers,32768,None)
    ctx.variant = helpers.resolve(strict=True).parent/"tw19depth6"
    ctx.variant_pins = parent.variant(ctx.variant)
    ctx.mp = SimpleNamespace(stage=parent.private(ctx.mp.stage,HERE=parent.Sources(ctx.variant)))
    return ctx


def expected(ctx,root,role,port):
    artifact = {k:ctx.variant_pins[k] for k in parent.TW}
    render = parent.private(parent.base.expected,spec=spec,SOURCES={**parent.wave.PINS,**artifact},
                            __file__=__file__)
    plan,files = render(ctx,root,role,port)
    args = plan["argv"]
    check(args[args.index("--max-model-len")+1]=="33280" and
          args[args.index("--gpu-memory-utilization")+1]=="0.94" and
          set(plan["plugin_hashes"])==set(parent.COMMON).union(parent.TW),"geometry or plugins")
    plan.update(depth_source=parent.VARIANT,reused_control=A_OWNER,prior_verifier=V_OWNER)
    return plan,files


run = parent.private(parent.base.run,expected=expected)


def controls(ctx,helpers):
    root = helpers.resolve(strict=True).parent
    receipt = root/"tw19wave"/"tw19-wa-audit.json"
    check(digest(receipt)==A_REPORT,"control report")
    # Use the exact same independent HTTP and input checks as the first pairing.
    a = base.audit(parent.base.setup(helpers,32768,None),ctx.scope/A_OWNER,"Aobs")
    check(read(receipt)["Aobs"]==json.loads(json.dumps(a["summary"])),"control changed")
    v = ctx.variant/"tw19-dv32-audit.json"
    check(digest(v)==V_REPORT,"Q32 verification report")
    verify = read(v)
    check(verify["mode"]=="verify" and verify["owner"]==V_OWNER and verify["true_same_input_check"]
          and verify["boundary_checks"]==51408 and verify["pins"]=={k:ctx.variant_pins[k] for k in parent.TW},
          "unqualified Q32 deployment")
    return a,verify


def audit(ctx,helpers,bowner):
    a,v = controls(ctx,helpers)
    inspect = parent.private(depth.bind_arm,entry=SimpleNamespace(
        private=parent.private, expected=expected, q64=parent.q64, COMMON=parent.COMMON, TW=parent.TW))
    b = inspect(ctx)(ctx,bowner,"Bobs")
    path = bowner/"Bobs"
    workspace = depth.reserve((path/"server.stdout").read_text(errors="replace"),"Bobs")
    selected = []
    for frame in b["layout"][-len(b["steps"]):]:
        p,c,d,g = base.observed.geometry(frame,32768)
        if p and d and 7168<=c+g<=8064 and (c+g)%2==0 and max(r[2] for r in frame)>256:
            selected.append(c+g)
    check(len(selected)==b["summary"]["eligible_steps"],"unexpected takeover geometry")
    return dict(Aobs=a["summary"],Bobs=b["summary"],length=32768,output=512,bs=32,
                reused_control_sha256=A_REPORT,prior_verification_sha256=V_REPORT,
                comparison=base.compare(a,b,True),workspace=workspace,
                rows_without_prior_coverage=sorted(set(selected)-set(v["selected_rows"])),
                server_admission_changed=True,native_free_scheduling=False,formal_performance=False)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("action",choices=("plan","run","audit"))
    p.add_argument("--helpers",required=True,type=Path)
    p.add_argument("--owner",type=Path)
    args=p.parse_args()
    check((args.action=="audit")==bool(args.owner),"owner argument")
    ctx=setup(args.helpers)
    if args.action=="audit":
        result=audit(ctx,args.helpers,args.owner)
    elif args.action=="plan":
        controls(ctx,args.helpers)
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        result=dict(reuse=A_OWNER,verified=V_OWNER,files=plan["plugin_hashes"])
    else:
        run(ctx,"Bobs")
        raise SystemExit(0)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
