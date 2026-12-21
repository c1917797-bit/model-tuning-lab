"""Independent Q64 replay for join25 C with the sealed 25-shape VTC guard.

In tw19wd: long26_order.py {plan,run,audit} --helpers D/pressure02
--frozen FILE --coverage-pin SHA256_OF_tw26-lv-coverage.json
Supply --owner MAIN_DIR only to audit. Only MAIN may launch run.
The model receives no original responses, sampler decisions or geometry.
A controlled replay and a same-input verify give no free-run timing credit.
"""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
from types import SimpleNamespace as NS

import guard_order23 as old
from guard_order23 import PAPER, base, check, digest, p, private, s, sha

HERE=Path(__file__).resolve().parent
TAG="tw26-lv"
MANIFEST="ec9fd3e353f3df67153688dd924b458535c989542014aec34e1cfb3ec4f4e67e"
BUDGET=PAPER/"stack64_budget22.py"
SOURCES={
    HERE/"guard_order23.py":"d1ca26a0a0c42e6605062eba4d04fac6d0cfdfca2efeb0a006a1b4d56c25eda8",
    HERE/"stack_order22.py":"f0d334670c2b527c51d22635a9c6e4f63240b5a38a72d615768f3e2ffca79621",
    PAPER/"long26.py":"32523f2edea1a3f0a330c7636e907fe5b667733da671cbb300f50a86277926af",
    BUDGET:"fc937efe211d38c03cc45a1ee35fbf931283e684c8c0a556e4861910f8c80d22",
}
for path,pin in SOURCES.items():
    check(sha(p.blob(path))==pin,"source drift "+path.name)
sys.path.insert(0,str(PAPER))
try:
    import long26 as m
finally:
    sys.path.pop(0)
check(Path(old.__file__).resolve()==HERE/"guard_order23.py"
      and Path(s.__file__).resolve()==HERE/"stack_order22.py"
      and Path(m.__file__).resolve()==PAPER/"long26.py" and m.review is old.g
      and old.MANIFEST==m.PARENT and m.SITE=={**old.g.SITE,"tw_lean.py":m.LEAN}
      and m.LEAN!=old.g.SITE["tw_lean.py"],"wrong Q64 sources")


def encoded(doc):
    return (json.dumps(doc,sort_keys=True,allow_nan=False)+"\n").encode()


def reopen_budget(h,frozen,deploy,owner,files):
    """The original budget launcher requires a clean q64_audit import."""
    args=["--deploy",str(deploy),"--manifest-sha256",MANIFEST,"--mode","verify",
          "--helpers",str(h),"--frozen",str(frozen),"--lists",str(deploy)]
    report=json.loads(files[".json"])
    code=0 if report["exact_streams"]==34 else 2
    check(files["-http-exit"].strip()==str(code).encode() and files["-coverage-exit"].strip()==b"0",
          "unfinished or mismatched HTTP/coverage audit")
    for action,tail,suffix,rc in (("plan",[],"-plan.json",0),
                                  ("audit",["--owner",str(owner)],".json",code)):
        result=subprocess.run([sys.executable,"-B",str(BUDGET),action,*args,*tail],
                              cwd=deploy,stdout=subprocess.PIPE,check=False)
        check(result.returncode==rc and result.stdout==files[suffix],"budget "+action+" drift")
    plan=json.loads(files["-plan.json"])
    budget=report["verify_budget"]
    check(budget["source"]==plan["proposed_verify_budget"] and budget["owner"]==owner.name
          and budget["source"]["manifest_sha256"]==MANIFEST
          and budget["source"]["wrapper_sha256"]==SOURCES[BUDGET]
          and plan["caller_env_matches_A"] is True and plan["native"]==report["A"]
          and plan["plugin_hashes"]==report["plugin_hashes"]==m.SITE
          and report["manifest_sha256"]==sha(p.blob(deploy/(owner.name+".evidence"))),
          "prior budget or baseline mismatch")
    return report


def checked_receipts(proven):
    check(proven==m.guard.ALLOWED and len(proven)==25 and all(
          tuple(map(int,k.split(","))) not in proven for k in old.REQUIRED),"wrong guard policy")
    def worker(data,rank,mode,pid):
        return old.g.check_worker(data,rank,mode,pid,proven)
    return private(s.receipts,SITE=m.SITE,stack=NS(base=s.stack.base,check_worker=worker))


def bind(ctx,h,frozen,pin,doc):
    deploy=h.parent/"tw26c64"
    files={suffix:p.blob(deploy/(TAG+suffix)) for suffix in (
        ".json","-plan.json","-extra.json","-projection.json","-vtc.json","-coverage.json",
        "-http-exit","-coverage-exit")}
    check(sha(files["-coverage.json"])==pin,"coverage pin mismatch")
    name=json.loads(files["-coverage.json"])["owner"]
    check(re.fullmatch(re.escape(TAG)+r"\.[a-zA-Z0-9_-]+",name),"wrong verification owner")
    owner=ctx.scope/name
    check(not owner.is_symlink() and p.blob(owner/"exit_code").strip()==b"0","verify incomplete")
    report=reopen_budget(h,frozen,deploy,owner,files)
    extra=m.proof(owner,deploy,doc)
    coverage=m.coverage(owner,deploy/(TAG+".json"),deploy/(TAG+"-vtc.json"))
    projected=coverage["projection"]
    check(coverage["owner"]==extra["owner"]==report["owner"]==name
          and coverage["mode"]==projected["mode"]==report["mode"]=="verify"
          and projected["true_same_input_check"] is True and projected["pins"]==m.SITE
          and projected["report_sha256"]==sha(files[".json"])
          and coverage["direct_sha256"]==sha(files["-vtc.json"])
          and extra["manifest_sha256"]==MANIFEST
          and encoded(coverage)==files["-coverage.json"] and encoded(extra)==files["-extra.json"]
          and encoded(projected)==files["-projection.json"],"current verification drift")
    receipts=checked_receipts(old.g.policy(owner))
    stats,_,calls,pairs=receipts(owner/"candidate"/"q38_weave","verify")
    selected=sorted({v["n"] for v in calls})
    n=len(calls)
    check(all(coverage[k]==v for k,v in stats.items() if k!="unique_shape_layers")
          and stats["verified_calls"]==stats["direct_calls"]>0
          and selected==projected["selected_rows"] and n==projected["eligible_steps"]==extra["verified_steps"]>0
          and extra["actual_input_checks"]==extra["boundary_checks"]==projected["boundary_checks"]==n*4*189
          and list(stats["projection_worker_sha256"].values())==extra["trace_sha256"],"incomplete prior")
    ctx.prior=dict(owner=name,files={TAG+k:sha(v) for k,v in files.items()},
                   selected_rows=selected,verified_shape_layers=len(pairs),
                   verified_direct=stats["verified_calls"],verification_only=True,
                   verify_evidence=report["manifest_sha256"],verify_exact_streams=report["exact_streams"],
                   verify_measured_exact=report["measured_exact"],verify_steps=n,
                   guard_layout_sha256=coverage["guard_layout_sha256"],
                   numerical_credit_for_fallback=False)
    ctx.covered=pairs
    return receipts


def preflight(prior,covered,events,rows):
    """Compare actual historical writes against C's own verify. Never steer execution."""
    required=set()
    rejected={}
    for event in events:
        if not event["hits"]:
            continue
        shape=tuple(event["shape"])
        label=",".join(map(str,shape))
        if shape in m.guard.ALLOWED:
            required.update((label,layer) for layer in event["hits"])
        else:
            rejected[label]=rejected.get(label,0)+len(event["hits"])
    check(required and rows and rejected==old.REQUIRED,"unexpected historical write set")
    missing=sorted(required-covered)
    absent=sorted(set(rows)-set(prior["selected_rows"]))
    return dict(required_shape_layers=len(required),guard_rejected_per_rank=rejected,
                missing_shape_layers=missing,missing_projection_rows=absent,
                ready=not missing and not absent)


def historical(ctx):
    # The original probe is already bound to Aobs by reopen_native. Recover
    # precise layer IDs, not a Cartesian product of observed shapes and layers.
    trace=ctx.scope/old.PB/"Bobs"/"q38_weave"
    proxy=NS(check_worker=p.wrapper.supplemental.check_worker,base=s.stack.base)
    _,events,_,_=private(s.receipts,stack=proxy)(trace,"measure")
    rows=s.read(HERE/"tw23-ra.retry1-audit.json")["vtc22"]["selected_rows"]
    return preflight(ctx.prior,ctx.covered,events,rows)


spec=private(s.spec,SITE=m.SITE)
expected=private(s.expected,spec=spec,__file__=__file__)
_run=private(s.run,_run=private(base.run,expected=expected))
guarded=private(old.guarded,g=NS(SITE=m.SITE),MANIFEST=MANIFEST,expected=expected)
compare=private(old.compare,guarded=guarded)


def setup(h,frozen,pin):
    check(re.fullmatch("[0-9a-f]{64}",pin),"coverage SHA-256 required")
    a,keys,ctx=old.reopen_native(h,frozen)
    deploy=h.parent/"tw26c64"
    doc=m.deploy(h.parent/"tw23guard64",deploy,False)
    check(doc["manifest_sha256"]==MANIFEST and doc["long26_parent"]==old.MANIFEST,
          "Q64 variant drift")
    deployment=private(s.deployment,SITE=m.SITE,STACK=MANIFEST)
    obs=NS(first=NS(render=p.render),RENDER=p.OBSERVER,PROBE=p.free.PROBE)
    configure=private(s.configure,SITE=m.SITE,STACK=MANIFEST,deployment=deployment,free=obs)
    configure(ctx,a[0],a[1],old.RA_PIN,deploy)
    check(ctx.length==65536 and ctx.keys==keys and ctx.binding["source"]==old.RA
          and ctx.rendered["tw_observe.py"]==p.OBSERVER and base.q64.sha_env(ctx.env)==ctx.env_sha,
          "wrong window or base")
    receipts=bind(ctx,h,frozen,pin,doc)
    ctx.binding.update(guard_parent=old.MANIFEST,logical_core=m.LEAN,ba_order="logical",
                       coverage_pin=pin,sources={path.name:value for path,value in SOURCES.items()})
    ctx.prior["historical"]=historical(ctx)
    return ctx,a,receipts


def run(ctx):
    check(ctx.prior["historical"]["ready"],"incomplete current verification coverage")
    _run(ctx)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    for name in ("helpers","frozen","owner"):
        cli.add_argument("--"+name,type=Path,required=name!="owner")
    cli.add_argument("--coverage-pin",required=True)
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    ctx,a,receipts=setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True),opt.coverage_pin)
    if opt.action=="run":
        run(ctx)
        return
    report=dict(prior=ctx.prior,binding=ctx.binding,length=65536,ordered_api_only=True,
                role_order=["Aobs","Bobs"],free_pair=False,formal=False,formal_performance=False,
                causal_attribution=False,numerical_gate_passed=False,only_ordered_replay=True,
                numerical_credit_for_fallback=False,merge_instrumented=False)
    ready=ctx.prior["historical"]["ready"]
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        report.update(plan_only=True,ready=ready,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                      launcher=plan["launcher_sha"])
    else:
        check(ready,"prior coverage")
        owner=opt.owner.resolve(strict=True)
        check(owner.parent==ctx.scope and owner.name not in (old.RA,old.PB,ctx.prior["owner"]),
              "independent replay owner required")
        report.update(compare(ctx,owner,a,receipts))
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if not ready or not report.get("replay_exact",True):
        raise SystemExit(2)


if __name__=="__main__":
    main()
