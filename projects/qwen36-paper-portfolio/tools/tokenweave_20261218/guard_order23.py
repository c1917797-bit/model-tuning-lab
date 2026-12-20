"""Run guarded Q64 Bobs on the observed native replay's admission order.

The only API steering data are input digests. Both observers use probe23.
This controlled diagnosis cannot establish free scheduling or performance.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import replay23 as replay
from replay23 import p, private, digest, check, sha, nat, base

HERE=Path(__file__).resolve().parent
PAPER=HERE if (HERE/"guard23_coverage.py").exists() else HERE.parent/"tw22paper"
sys.path.insert(0,str(PAPER))
try:
    import guard23_coverage as g
finally:
    sys.path.pop(0)
s=p.stack
MANIFEST="8730495af68be76e51d25af45156876e48ef7587d58e8193782782c2860b644c"
RA="tw23-ra.retry1.5eUvYvum"
PB="tw23-pb.YXMjL1go"
GV="tw23-gv.5kpROBEu"
RA_PIN="effbf6cd2e24502adece0be86ee8a62cbc1e6559957aef895edb52114b3d184b"
FILES={
    "tw23-gv-coverage.json": "e4ffcd848ad8f3c4034d2f42575e736f68c69ccd817926a7efe6fb6cf673afb2",
    "tw23-gv-extra.json": "6c77e339dbc1a1853087e88cb15653d375978c14d7b89d53c880d171602158a5",
    "tw23-gv-plan.json": "7f7c8d12b2e2cc70a83b29fd62d3f8a99a1da37fbc818de202e0650eddcdaad0",
    "tw23-gv-projection.json": "906f7f3618f6fbaa596582a7595e2062ac1ae4db41804e4762e85dc51ba3ceea",
    "tw23-gv-vtc.json": "6f97bd2f4124e90cf9f6b404e6837a713d360c28a67945537c7e61acd4d5be7e",
    "tw23-gv.json": "6e0a97ff5fb74150e67c9bb308ed8320d125d3b9a4593b273f042eee8314a8ac"
}
REQUIRED={"20,4480,0,20":48,"20,6272,0,20":48}


def reopen_native(h,frozen):
    check(digest(replay.__file__)=="96c7f1d2470f083e2e9847d36579a94acba991b2206b6f3ab4aebca7dcf35a0b"
          and digest(g.__file__)=="55e64567fa92ecc1f9e47a70047b34a85b82310203b87f85300829c44e354d16"
          and Path(g.__file__).resolve()==PAPER/"guard23_coverage.py","source drift")
    ctx=p.setup(h,frozen)
    prev,b=replay.prepare(ctx,ctx.scope/PB)
    a=replay.inspect(prev,ctx.scope/RA)
    summary=private(replay.compare,inspect=lambda context,owner:a)(prev,b,ctx.scope/RA)
    report=dict(binding=prev.binding,length=65536,prior=prev.prior,role_order=["Aobs","Bobs"],
                free_pair=False,ordered_api_only=True,formal=False,formal_performance=False,
                causal_attribution=False,numerical_gate_passed=False,**summary)
    path=HERE/"tw23-ra.retry1-audit.json"
    check(digest(path)==RA_PIN and p.blob(path)==(json.dumps(report,sort_keys=True,allow_nan=False)+"\n").encode()
          and {k for k,v in summary["gates"].items() if not v}=={"gdn_coverage"}
          and summary["vtc22"]["unverified_shape_layer_count"]==96
          and sorted(summary["vtc22"]["unverified_shapes"])==sorted(REQUIRED),
          "native replay or original coverage drift")
    return a,prev.keys,ctx


def bind(ctx,deploy):
    verify=ctx.scope/GV
    check(not verify.is_symlink() and s.read(verify/"exit_code")==0,"verification incomplete")
    for f,pin in FILES.items():
        check(sha(p.blob(deploy/f))==pin,"verification file drift "+f)
    proof=s.read(deploy/"tw23-gv-extra.json")
    coverage=g.inspect(verify,deploy/"tw23-gv.json",deploy/"tw23-gv-vtc.json")
    check(json.loads(json.dumps(coverage))==s.read(deploy/"tw23-gv-coverage.json")
          and coverage["mode"]=="verify" and coverage["owner"]==proof["owner"]==GV
          and proof["manifest_sha256"]==MANIFEST,"verification drift")
    proven=g.policy(verify)
    def worker(data,rank,mode,pid):
        return g.check_worker(data,rank,mode,pid,proven)
    receipts=private(s.receipts,SITE=g.SITE,stack=NS(base=s.stack.base,check_worker=worker))
    stats,_,calls,pairs=receipts(verify/"candidate"/"q38_weave","verify")
    selected=sorted({v["n"] for v in calls})
    projected=coverage["projection"]
    check(projected["true_same_input_check"] and projected["pins"]==g.SITE
          and stats["verified_calls"]==stats["direct_calls"]==coverage["verified_calls"]==54528
          and selected==projected["selected_rows"] and len(calls)==proof["verified_steps"]==273
          and proof["actual_input_checks"]==proof["boundary_checks"]==projected["boundary_checks"]==206388
          and list(stats["projection_worker_sha256"].values())==proof["trace_sha256"],"incomplete prior")
    ctx.prior=dict(owner=GV,files=FILES,selected_rows=selected,verified_shape_layers=len(pairs),
                   verified_direct=stats["verified_calls"],verification_only=True)
    ctx.covered=pairs
    return receipts


spec=private(s.spec,SITE=g.SITE)
expected=private(s.expected,spec=spec,__file__=__file__)
run=private(base.run,expected=expected)


def setup(h,frozen):
    a,keys,ctx=reopen_native(h,frozen)
    deploy=h.parent/"tw23guard64"
    deployment=private(s.deployment,SITE=g.SITE,STACK=MANIFEST)
    obs=NS(first=NS(render=p.render),RENDER=p.OBSERVER,PROBE=p.free.PROBE)
    configure=private(s.configure,SITE=g.SITE,STACK=MANIFEST,deployment=deployment,free=obs)
    configure(ctx,a[0],a[1],RA_PIN,deploy)
    check(ctx.keys==keys and ctx.binding["source"]==RA and ctx.rendered["tw_observe.py"]==p.OBSERVER
          and base.q64.sha_env(ctx.env)==ctx.env_sha,"wrong window or base")
    return ctx,a,bind(ctx,deploy)


def guarded(ctx,owner,receipts):
    direct=private(s.check_direct,receipts=receipts)
    free=NS(obs=p.free.obs,first=NS(audit=p.first_audit))
    inspect=private(s.inspect,SITE=g.SITE,STACK=MANIFEST,expected=expected,free=free,check_direct=direct)
    b,y,stats,missing=inspect(ctx,owner)
    root=owner/"Bobs"
    info,records=p.projection(root,b,y)
    b["summary"].update(projection=info,first_trace_sha256=y["trace_sha256"],
                        vtc22=stats,uncovered_rows=missing)
    _,events,_,_=receipts(root/"q38_weave","measure",stats["pids"])
    rejected={",".join(map(str,e["shape"])):e["fallback"]["unverified_shape"]
              for e in events if "unverified_shape" in e["fallback"]}
    return (b,y,records),rejected


def compare(ctx,owner,a,receipts):
    source,rejected=guarded(ctx,owner,receipts)
    out=private(replay.compare,inspect=lambda context,path:a)(ctx,source,owner)
    b=source[0]
    out["gates"].update(candidate_order=b["first"]==b["dispatched"]==ctx.keys[2:],
                        two_rejections=rejected==REQUIRED and
                        out["vtc22"]["fallback_per_rank"].get("unverified_shape")==96)
    out["guard_rejected_per_rank"]=rejected
    out["replay_exact"]=all(out["gates"].values())
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    for name in ("helpers","frozen","owner"):
        cli.add_argument("--"+name,type=Path,required=name!="owner")
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    ctx,a,receipts=setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    report=dict(prior=ctx.prior,binding=ctx.binding,ordered_api_only=True,role_order=["Aobs","Bobs"],
                free_pair=False,formal=False,formal_performance=False,causal_attribution=False,
                numerical_gate_passed=False,only_ordered_replay=True)
    if opt.action=="run":
        run(ctx,"Bobs")
        raise SystemExit(0)
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        report.update(plan_only=True,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                      launcher=plan["launcher_sha"])
    else:
        report.update(compare(ctx,opt.owner.resolve(strict=True),a,receipts))
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if not report.get("replay_exact",True):
        raise SystemExit(2)
