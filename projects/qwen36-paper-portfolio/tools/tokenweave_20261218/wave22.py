"""Three-piece Q64: bind the closed boundary receipt and reuse only the ordered A."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import alt_wave as old
from wave_depth_entry import private, base, TW, Sources
from q64_audit import check, digest, read, closed

MANIFEST = "5a09b4ec6b2abe04f1addeb5686308a9ad4c10c3f3391a5baafa4fb2a044901d"
ALT_ENTRY = "234d4ca0bd9e56eb32288dcd6ef7ded9c6fdba93c6e9cfb31c245daa45c9c077"
BUDGET = "75a494749b9f6b7ecf8c1fe884b03872c0e20cb9ff5bd30c5bf980ec831fa4a3"
REPORT = "3efc80ee347c29781f08808812bb582e2c227f5a305a2b9bffef813b651020fd"
PROOF = "tw21-tv64.0fPp4vaU"
VARIANT = private(old.variant,ALT=MANIFEST)


def validate(d,pins,ctx):
    b,w = d["B"],d["workers"]
    n = b["eligible_steps"]
    rows = sorted(map(int,b["selected_rows"]))
    check(d["owner"]==PROOF and d["mode"]=="verify" and d["prompts_sha"]==ctx.pins["prompts"]
          and d["plugin_hashes"]=={k:pins[k] for k in TW}
          and d["verify_budget"]["source"]["manifest_sha256"]==MANIFEST,"Q64 proof binding")
    check(n==sum(b["selected_rows"].values())==w["observed_steps_per_rank"]>0
          and w["same_input_boundary_checks"]==n*4*189 and not w["first_hit_only"]
          and rows==sorted(set(rows)), "Q64 incomplete boundary verification")
    return dict(owner=PROOF,report_sha256=REPORT,receipt_sha256=REPORT,eligible_steps=n,
                selected_rows=rows,prior_boundary_checks=n*4*189,coverage_only=True)


def bind(ctx,helpers,frozen):
    folder=helpers.parent/"tw21tl"
    check(digest(old.__file__)==ALT_ENTRY,"wave helper changed")
    ctx.variant=folder
    ctx.variant_pins=VARIANT(folder)
    wrapper=helpers.parent/"tw21paper"/"q64_budget21.py"
    receipt=folder/"tw21-tv64.json"
    owner=ctx.scope/PROOF
    check(digest(wrapper)==BUDGET and digest(receipt)==REPORT,"prior hashes")
    closed(owner)
    actual=old.replay(folder,[wrapper,"audit","--deploy",folder,"--manifest-sha256",MANIFEST,
             "--helpers",helpers,"--frozen",frozen,"--lists",folder,"--mode","verify",
             "--owner",owner],(2,))
    check(actual==read(receipt),"independent Q64 proof changed")
    ctx.proof=validate(actual,ctx.variant_pins,ctx)
    ctx.proof["plan_sha256"]=digest(owner/"candidate"/"ENTRY_PLAN.json")
    ctx.mp=SimpleNamespace(stage=private(ctx.mp.stage,HERE=Sources(folder)))
    return ctx


expected=private(old.expected,ALT=MANIFEST)
run=private(base.run,expected=expected)
audit=private(old.audit,ALT=MANIFEST,expected=expected)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--frozen",required=True,type=Path)
    parser.add_argument("--owner",type=Path)
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner),"owner role")
    h=args.helpers.resolve(strict=True)
    f=args.frozen.resolve(strict=True)
    ctx=base.setup(h,65536,f)
    a=old.control(ctx,h.parent)
    bind(ctx,h,f)
    if args.action=="run":
        run(ctx,"Bobs")
        return
    if args.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        check(old.parent.q64.sha_env(ctx.env)==ctx.env_sha,"base env")
        out=dict(reuse=plan["reused_control"],verified=ctx.proof,files=plan["plugin_hashes"],
                 plan_only=True,ordered_only=True)
    else:
        out=audit(ctx,a,args.owner.resolve(strict=True))
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if args.action=="audit" and (out["rows_without_prior_coverage"] or
                               out["comparison"].get("measured_exact")!=32):
        raise SystemExit(2)


if __name__=="__main__":
    main()
