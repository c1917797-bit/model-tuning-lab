"""Q32 ordered native replay for the full-attention-only norm24 plugin.

Place beside stack_order22.py under D/tw19wd.
order24.py {plan,run,audit} --helpers D/pressure02 [--owner BOBS_OWNER]
Reuse the Aobs recorded in tw19-obs32b-audit.json. Only prompt digests in
first-seen order enter the API window. No forced output, no timing credit.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import stack_order22 as s
from stack_order22 import base, blob, sha, check, digest, private

HERE=Path(__file__).resolve().parent
PAPER=HERE if (HERE/"norm24_plugin.py").is_file() else HERE.parent/"tw22paper"
ENTRY="f0d334670c2b527c51d22635a9c6e4f63240b5a38a72d615768f3e2ffca79621"
GENERATOR="0dd19f3133e33ecfac60801399fa74819655c3dc51bd231a99c41bf6fa6e52e2"
STACK="44f2ab1f3685acfd0b324307816cc5e6c0d9e43516a418665180ad849eb08759"
SITE=dict(s.SITE)
SITE.update({"tw_live.py":"a6af280c3d93f80bacc7d37c047b5beda7abab8bbb1c54058f65313eaef27288",
             "tw_lean.py":"991717e4f17d3c5228454fd4546b41bbe85c1982fbad7021cbdf0a4ee07c91bf"})
TAG="tw24-pv"
check(Path(s.__file__).resolve()==HERE/"stack_order22.py" and digest(s.__file__)==ENTRY,
      "order entry drift")
gen=base.q64.load(PAPER/"norm24_plugin.py",GENERATOR)


def deployment(folder):
    check(folder.name=="tw24p32" and digest(PAPER/"vtc22_coverage.py")==s.VTC,
          "coverage source or deployment")
    doc=gen.deploy(folder.parent/"tw22stack",folder,"full")
    check(doc["manifest_sha256"]==STACK and doc["norm24_base"]==s.SHORT
          and doc["measure_host_depth"]==2 and doc["measure_buffers"]==doc["verify_buffers"]==6
          and {k:doc["files"][k] for k in SITE}==SITE,"wrong norm24 full deployment")
    return NS(doc=doc,inspect_workers=workers)


_receipts=private(s.receipts,SITE=SITE)


def receipts(trace,mode,expected_pids=None):
    check(mode in ("verify","measure"),"unknown mode")
    report,events,calls,pairs=_receipts(trace,mode,expected_pids)
    check(mode=="verify" or len(calls)==1,"first-hit only")
    for i,r in enumerate(calls,1):
        n=r["n"]
        check(r["step"]==i and type(n) is int and 7168<=n<=8064 and n%2==0
              and r["k"]==((n+576)//1152)*384 and r["calls"]==63 and
              (r["route24"],r["ba_calls"],r["full_calls"])==("full",0,16),
              "incomplete full-only projection")
        if mode=="verify":
            check(r["checks"]==r["input_checks"]==189 and r["ba_checks"]==0 and
                  r["failed"]==r["input_failed"]==r["ba_failed"]==[],"prior numerical gate")
        else:
            check(not {"checks","input_checks","failed","input_failed","ba_checks","ba_failed"} & r.keys(),
                  "unexpected verification in Bobs")
    return report,events,calls,pairs


def workers(root,pins,hits,mode):
    check(mode=="measure" and pins==SITE and hits,"Bobs plugin selection")
    report,_,calls,_=receipts(root/"q38_weave",mode)
    check(calls[0]["n"]==hits[0],"observed first-hit rows")
    return dict(mode=mode,trace_sha256=report["projection_worker_sha256"],
                observed_steps_per_rank=1,observed_layers_per_rank=63,first_hit_only=True,
                same_input_boundary_checks=0,boundary_scope=[],route24="full",
                observed_full_calls_per_rank=16,observed_ba_calls_per_rank=0)


def configure(ctx,arm,receipt,root):
    check(ctx.length==s.Q32,"Q32 only")
    private(s.configure,SITE=SITE,STACK=STACK,deployment=deployment)(
        ctx,arm,None,receipt,root/"tw24p32")
    ctx.binding.update(route24="full",order_entry=ENTRY,generator=GENERATOR)


def bind_prior(ctx,root):
    folder=root/"tw24p32"
    doc=ctx.inspector.doc
    names=(".json","-audit.json","-extra.json","-coverage.json","-http-exit","-coverage-exit")
    files={TAG+suffix:blob(folder/(TAG+suffix)) for suffix in names}
    general,live,direct,cov,http_exit,coverage_exit=map(json.loads,files.values())
    name=live["owner"]
    check(name.startswith(TAG+".") and Path(name).name==name and ctx.scope==root.parent and
          name==cov["owner"]==direct["owner"] and cov["mode"]==live["mode"]==direct["mode"]=="verify"
          and live["pins"]==SITE and live["route24"]=="full" and live["true_same_input_check"] is True,
          "prior identity")
    check(coverage_exit==0 and http_exit==(0 if general["exact_streams"]==34 else 2) and
          live["report_sha256"]==sha(files[TAG+".json"]),"prior HTTP and coverage receipts")
    owner=ctx.scope/name
    check(owner.is_dir() and not owner.is_symlink(),"prior owner")
    s.free.obs.svc.closed(owner)
    auditor=base.q64.load(folder/"audit_live.py",doc["files"]["audit_live.py"])
    fresh=auditor.inspect(owner,general)
    fresh.update(owner=name,report_sha256=sha(files[TAG+".json"]))
    check(json.loads(json.dumps(fresh))==live,"projection verification changed")
    rebuilt=gen.coverage(doc,owner,folder/(TAG+"-audit.json"),folder/(TAG+"-extra.json"))
    check(json.loads(json.dumps(rebuilt))==cov,"prior coverage changed")
    stats,_,calls,pairs=receipts(owner/"candidate"/"q38_weave","verify")
    n=len(calls)
    selected=sorted({r["n"] for r in calls})
    check(all(cov[k]==v for k,v in stats.items() if k!="unique_shape_layers")
          and cov["verified_calls"]==cov["direct_calls"]>0
          and n==live["eligible_steps"]==cov["consumer_trace_steps_per_rank"]
          and selected==live["selected_rows"] and live["ba_checks"]==0
          and live["actual_input_checks"]==live["boundary_checks"]==n*4*189,
          "prior coverage drift")
    ctx.prior=dict(owner=name,manifest_sha256=STACK,files={k:sha(v) for k,v in files.items()},
                   selected_rows=selected,verified_steps=n,verified_shape_layers=len(pairs),
                   verified_direct=stats["verified_calls"],verified_full_calls=16*n*4,
                   same_input_checks=live["boundary_checks"],actual_input_checks=live["actual_input_checks"],
                   prior_free_http_exact=general["exact_streams"],verification_only=True)
    ctx.covered=pairs


spec=private(s.spec,SITE=SITE)
expected=private(s.expected,spec=spec,__file__=__file__)
run=private(s.run,_run=private(base.run,expected=expected))
check_direct=private(s.check_direct,receipts=receipts)
inspect=private(s.inspect,SITE=SITE,STACK=STACK,expected=expected,check_direct=check_direct)
_compare=private(s.compare,inspect=inspect)


def compare(ctx,arm,owner):
    report=_compare(ctx,arm,None,owner)
    tw=report["Bobs"]["weave"]
    report["gates"]["full_only"]=(tw["route24"]=="full" and
          tw["observed_full_calls_per_rank"]==16 and tw["observed_ba_calls_per_rank"]==0)
    report.update(replay_exact=all(report["gates"].values()),formal_performance=False,
                  free_admission=False,role_order=["Aobs","Bobs"])
    return report


def setup(helpers):
    ctx,arm,initial,receipt=s.open_native(helpers,s.Q32,None)
    check(initial is None and arm["summary"]["owner"]=="tw19-obs32a.FJ0XuUzu","native observer")
    configure(ctx,arm,receipt,helpers.parent)
    check(base.q64.sha_env(ctx.env)==ctx.env_sha,"base environment")
    return ctx,arm


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--helpers",type=Path,required=True)
    cli.add_argument("--owner",type=Path)
    args=cli.parse_args()
    check(bool(args.owner)==(args.action=="audit"),"audit requires --owner")
    helpers=args.helpers.resolve(strict=True)
    ctx,arm=setup(helpers)
    if args.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        out=dict(plan_only=True,length=ctx.length,role="Bobs",binding=ctx.binding,
                 plugins=plan["plugin_hashes"],env=plan["plugin_env"],launcher=plan["launcher_sha"],
                 verification_required_at_run=True,verification_tag=TAG,formal=False)
    else:
        bind_prior(ctx,helpers.parent)
        if args.action=="run":
            run(ctx)
            raise SystemExit(0)
        out=compare(ctx,arm,args.owner.resolve(strict=True))
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if not out.get("replay_exact",True):
        raise SystemExit(2)
