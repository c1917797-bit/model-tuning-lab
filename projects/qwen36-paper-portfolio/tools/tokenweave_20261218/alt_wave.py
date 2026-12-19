"""Run Bobs only. Reopen the original wave A and the matching ALT boundary owner."""
import argparse
from collections import Counter
from copy import copy
import json
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import audit_wave as base
import audit_wave_depth as depth
import wave_depth_entry as parent
from q64_audit import check, closed, digest, read

HERE = Path(__file__).resolve().parent
ALT = "f57065e79ddd85a8240efa0fc5c4750b289fb376bae894c60bae2afa0c489a09"
CONTROLS = {
    32768: ("tw19-wa.fpq2QLkd","tw19wave/tw19-wa-audit.json",
            "07938aecc65ec56343155d596c229580990505ccbeb8897d97aff4b1ee0cf882"),
    65536: ("tw19-wda.LnOJYWUo","tw19wd/tw19-wda-audit.json",
            "386903fdcd7a53738e8dfc593224ddcbba60dbfe7cc58514c1f2d3c1fdd6654c"),
}


def variant(folder):
    def checked(name,pin):
        path = folder/name
        check(not path.is_symlink() and path.is_file() and digest(path)==pin,"ALT drift "+name)
        return path
    check(not folder.is_symlink(),"variant symlink")
    doc = read(checked("LEAN_VARIANT.json",ALT))
    check(doc["alt_base"]==parent.VARIANT and doc["internal_residual_edges"]==62
          and doc["restore"]=="select" and doc["measure_host_depth"]==2
          and doc["measure_buffers"]==doc["verify_buffers"]==6,"wrong ALT scope")
    for name,pin in doc["files"].items():
        checked(name,pin)
    pins = doc["files"]
    check(pins["tw_capture.py"]==parent.base.SOURCES["tw_capture.py"] and
          pins["tw_stream.py"]==parent.base.SOURCES["tw_stream.py"],"shared module drift")
    return pins


def spec(role,length):
    check(role=="Bobs" and length in CONTROLS,"ALT is Bobs only")
    for name,pin in parent.CONTROL.items():
        check(digest(HERE/name)==pin,"admission source drift "+name)
    doc = parent.wave.spec(role,length)
    weave = doc["plugins"][-1]
    check(weave["key"]=="q38_weave" and weave["env"]["Q38_WEAVE_MODE"]=="measure","plugin role")
    weave["files"].append("tw_lean.py")
    return doc


def expected(ctx,root,role,port):
    artifact = {k:ctx.variant_pins[k] for k in parent.TW}
    render = parent.private(parent.base.expected,spec=spec,SOURCES={**parent.wave.PINS,**artifact},
                            __file__=__file__)
    plan,files = render(ctx,root,role,port)
    args = plan["argv"]
    pins = plan["plugin_hashes"]
    check(args[args.index("--max-model-len")+1]==str(ctx.length+512) and
          args[args.index("--gpu-memory-utilization")+1]=="0.94" and
          set(pins)==set(parent.COMMON).union(parent.TW) and
          all(pins[k]==v for k,v in artifact.items()) and
          all(pins[k]==parent.wave.PINS[k] for k in ("tw_wave.py","tw_observe.py")),
          "private site or budget drift")
    plan.update(alt_source=ALT,reused_control=CONTROLS[ctx.length][0],
                reused_control_sha256=CONTROLS[ctx.length][2],prior_verification=ctx.proof)
    return plan,files


run = parent.private(parent.base.run,expected=expected)


def control(ctx,root):
    name,rel,pin = CONTROLS[ctx.length]
    receipt = root/rel
    check(not receipt.is_symlink() and digest(receipt)==pin,"control report drift")
    if ctx.length==32768:
        a = base.audit(ctx,ctx.scope/name,"Aobs")
    else:
        original = parent.configure(copy(ctx),root/"tw19depth6")
        a = depth.audit(original,ctx.scope/name,"Aobs")
    check(read(receipt)["Aobs"]==json.loads(json.dumps(a["summary"])),"reopened control changed")
    return a


def replay(folder,argv,allowed):
    # The original verifier imports its own pinned helpers and reopens actual SSE,
    # worker events and engine logs. A nonzero HTTP mismatch is separate from
    # a failed boundary check. No command in this adapter runs a verify service.
    p = subprocess.run([sys.executable,"-B",*map(str,argv)],cwd=folder,
                       stdout=subprocess.PIPE,check=False)
    check(p.returncode in allowed,"ALT verification replay failed")
    return json.loads(p.stdout)


def verify(ctx,owner,helpers,frozen):
    owner = owner.resolve(strict=True)
    check(owner.parent==ctx.scope and owner.name not in (ctx.baseline,CONTROLS[ctx.length][0]),
          "verify owner scope")
    closed(owner)
    folder = ctx.variant
    root = owner/"candidate"
    plan = read(root/"ENTRY_PLAN.json")
    pins = {k:ctx.variant_pins[k] for k in parent.TW}
    check(plan["arm"]=="B" and plan["pins"]==ctx.pins and plan["base_env_sha"]==ctx.env_sha
          and plan["argv"]==parent.base.command(ctx,plan["port"]) and
          plan["spec"]==read(folder/"verify.json") and plan["plugin_hashes"]==pins and
          plan["plugin_env"]["Q38_WEAVE_MODE"]=="verify" and
          all(digest(root/"site"/k)==pin for k,pin in pins.items()) and
          read(root/"cleanup.json")==dict(pid=read(root/"pid.json")["pid"],server_exit=0),
          "ALT verification stage mismatch")
    if ctx.length==32768:
        report = folder/"tw19-av32.json"
        receipt = folder/"tw19-av32-audit.json"
        verified = replay(folder,[folder/"audit_live.py",owner,report],(0,))
        check(verified==read(receipt) and verified["report_sha256"]==digest(report)
              and verified["true_same_input_check"] and verified["pins"]==pins,
              "reopened Q32 verification mismatch")
        steps = verified["eligible_steps"]
        rows = verified["selected_rows"]
        checks = verified["boundary_checks"]
    else:
        report = receipt = folder/"tw19-av64.json"
        verified = replay(folder,[folder/"q64_live.py","audit","--helpers",helpers,
                          "--frozen",frozen,"--lists",folder,"--mode","verify","--owner",owner],(0,2))
        check(verified==read(receipt) and verified["plugin_hashes"]==pins
              and verified["prompts_sha"]==ctx.pins["prompts"],"reopened Q64 verification mismatch")
        stats = verified["B"]
        steps = stats["eligible_steps"]
        rows = sorted(map(int,stats["selected_rows"]))
        checks = verified["workers"]["same_input_boundary_checks"]
        check(sum(stats["selected_rows"].values())==steps and
              verified["workers"]["observed_steps_per_rank"]==steps,"Q64 proof coverage")
    check(verified["owner"]==owner.name and verified["mode"]=="verify" and
          rows and rows==sorted(set(rows)) and 0<len(rows)<=steps and checks==steps*63*3*4,
          "incomplete ALT boundaries")
    return dict(owner=owner.name,report_sha256=digest(report),receipt_sha256=digest(receipt),
                plan_sha256=digest(root/"ENTRY_PLAN.json"),eligible_steps=steps,selected_rows=rows,
                prior_boundary_checks=checks,coverage_only=True)


def setup(helpers,length,frozen,verified):
    check(length in CONTROLS and (length==65536)==bool(frozen),"frozen is required for Q64 only")
    root = helpers.parent
    ctx = parent.base.setup(helpers,length,frozen)
    a = control(ctx,root)
    ctx.variant = root/"tw19altlive"
    ctx.variant_pins = variant(ctx.variant)
    ctx.proof = verify(ctx,verified,helpers,frozen)
    ctx.mp = SimpleNamespace(stage=parent.private(ctx.mp.stage,HERE=parent.Sources(ctx.variant)))
    return ctx,a


def audit(ctx,a,owner):
    # Use the original measurement and service auditors with a separate private
    # stage descriptor. This does not change validation for the archived arms.
    adapter = SimpleNamespace(private=parent.private,expected=expected,q64=parent.q64,
                              COMMON=parent.COMMON,TW=parent.TW,VARIANT=ALT)
    bind = parent.private(depth.bind_arm,entry=adapter)
    if ctx.length==65536:
        b = parent.private(depth.audit,bind_arm=bind,entry=adapter)(ctx,owner,"Bobs")
        rows = b["summary"]["geometry"]["eligible_rows"]
        comparison = depth.compare(a,b,True)
    else:
        b = bind(ctx)(ctx,owner,"Bobs")
        log = "\n".join((owner/"Bobs"/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
        rows = Counter()
        for frame in b["layout"][-len(b["steps"]):]:
            p,c,d,g = base.observed.geometry(frame,ctx.length)
            if p and d and 7168<=c+g<=8064 and (c+g)%2==0 and max(r[2] for r in frame)>256:
                rows[c+g] += 1
        b["summary"].update(workspace=depth.reserve(log,"Bobs"),memory_utilization=0.94)
        comparison = base.compare(a,b,True)
    check(sum(rows.values())==b["summary"]["eligible_steps"]>0,"unexpected eligible rows")
    missing = sorted(set(rows)-set(ctx.proof["selected_rows"]))
    return dict(Aobs=a["summary"],Bobs=b["summary"],length=ctx.length,output=512,bs=32,
                reused_control_sha256=CONTROLS[ctx.length][2],prior_verification=ctx.proof,
                alt_source=ALT,comparison=comparison,eligible_rows=rows,
                rows_without_prior_coverage=missing,prior_shape_coverage_complete=not missing,
                simultaneous_http=True,server_admission_changed=True,native_free_scheduling=False,
                formal_performance=False,numerical_gate_passed=False,same_schedule_certified=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("length",type=int,choices=tuple(CONTROLS))
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--verified",required=True,type=Path)
    parser.add_argument("--frozen",type=Path)
    parser.add_argument("--owner",type=Path)
    args = parser.parse_args()
    check((args.action=="audit")==bool(args.owner),"owner argument")
    helpers = args.helpers.resolve(strict=True)
    frozen = args.frozen.resolve(strict=True) if args.frozen else None
    ctx,a = setup(helpers,args.length,frozen,args.verified)
    if args.action=="run":
        run(ctx,"Bobs")
        return
    if args.action=="plan":
        plan,_ = expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        result = dict(plan_only=True,authorized_run=False,length=ctx.length,
                      reuse=plan["reused_control"],verified=ctx.proof,alt_source=ALT,
                      files=plan["plugin_hashes"],base_env_match=parent.q64.sha_env(ctx.env)==ctx.env_sha)
    else:
        result = audit(ctx,a,args.owner.resolve(strict=True))
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if result.get("rows_without_prior_coverage"):
        raise SystemExit(2)


if __name__=="__main__":
    main()
