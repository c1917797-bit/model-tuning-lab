"""Independent Q32 ordered replay for the sealed join25 C deployment.

Run from tw19wd: cross26_order.py {plan,run,audit} --helpers D/pressure02
and add --owner MAIN_DIR only to audit. As with stack_order22, the API
receives only first-seen prompt digests. No responses or sampler events
are supplied to the model. An ordered match earns no free-run timing credit.
"""
import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS

import stack_order22 as s
from stack_order22 import base, blob, sha, check, digest, private

HERE=Path(__file__).resolve().parent
PAPER=HERE if (HERE/"cross26_build.py").is_file() else HERE.parent/"tw22paper"
ENTRY="f0d334670c2b527c51d22635a9c6e4f63240b5a38a72d615768f3e2ffca79621"
PATCH="99a524a6c7cf01f137bb2ba617be533c22659b000c6024139a22df4fceb185c1"
PARENT_LEAN="bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d"
LEAN="edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a"
GENERATOR="8e5441546c1329157b73270e096440552d00f14d5750270d0a7ab6e489a5f67e"
STACK="b3955acc1a0ad7c981bca1f34d300b3122612b4441e822912c431fee11bb6ccc"
PRIOR="aa844f15184d6817ed70f970287dcbef0ddc0b21016d7831127b2de6e669d1f6"
TAG="tw26-cv"
SITE={**s.SITE,"tw_lean.py":LEAN}
check(Path(s.__file__).resolve()==HERE/"stack_order22.py" and digest(s.__file__)==ENTRY
      and s.SITE["tw_lean.py"]==PARENT_LEAN and LEAN!=PARENT_LEAN,"order source drift")


def generator():
    check(digest(PAPER/"cross26.py")==PATCH and digest(PAPER/"vtc22_coverage.py")==s.VTC,
          "projection or coverage helper drift")
    sys.path.insert(0,str(PAPER))
    try:
        mod=base.q64.load(PAPER/"cross26_build.py",GENERATOR)
    finally:
        sys.path.pop(0)
    return mod


def deployment(folder):
    parent=folder.parent/"tw22stack"
    check(folder.name=="tw26c32" and folder.is_dir() and not folder.is_symlink()
          and parent.is_dir() and not parent.is_symlink(),"deployment path")
    check(sha(blob(parent/"LEAN_VARIANT.json"))==s.SHORT and
          sha(blob(folder/"LEAN_VARIANT.json"))==STACK,"stack manifest drift")
    gen=generator()
    doc=gen.deploy(parent,folder,route="logical")
    check(doc["manifest_sha256"]==STACK and doc["measure_host_depth"]==2
          and doc["measure_buffers"]==doc["verify_buffers"]==6,"wrong stack")
    for f,pin in SITE.items():
        check(sha(blob(parent/f))==s.SITE[f] and doc["files"][f]==pin==sha(blob(folder/f)),
              "runtime source drift "+f)
    return NS(doc=doc,gen=gen,inspect_workers=workers)


_receipts=private(s.receipts,SITE=SITE)


def receipts(trace,mode,expected_pids=None):
    check(mode in ("verify","measure"),"mode")
    report,events,calls,pairs=_receipts(trace,mode,expected_pids)
    check(mode=="verify" or len(calls)==1,"first-hit only")
    for i,r in enumerate(calls,1):
        n=r["n"]
        check(type(n) is int and 7168<=n<=8064 and n%2==0 and r["step"]==i
              and r["k"]==((n+576)//1152)*384 and r["calls"]==63,
              "incomplete logical merge coverage")
        if mode=="verify":
            check(r["checks"]==r["input_checks"]==189 and r["failed"]==r["input_failed"]==[],
                  "prior numerical checks")
        else:
            check(not {"checks","input_checks","failed","input_failed"}.intersection(r),
                  "verification in Bobs")
    return report,events,calls,pairs


def workers(root,pins,hits,mode):
    check(mode=="measure" and pins==SITE and hits,"Bobs plugin selection")
    report,_,calls,_=receipts(root/"q38_weave",mode)
    check(calls[0]["n"]==hits[0],"observed first-hit rows")
    return dict(mode=mode,trace_sha256=report["projection_worker_sha256"],
                observed_steps_per_rank=1,observed_layers_per_rank=63,first_hit_only=True,
                same_input_boundary_checks=0,boundary_scope=[],core_sha256=LEAN,
                merge_scope="source binding and first projection hit only")


def configure(ctx,arm,receipt,root):
    check(ctx.length==s.Q32,"Q32 only")
    private(s.configure,SITE=SITE,STACK=STACK,deployment=deployment)(
        ctx,arm,None,receipt,root/"tw26c32")
    ctx.binding.update(order_entry=ENTRY,generator=GENERATOR,projection_builder=PATCH,
                       parent_stack=s.SHORT,parent_core=PARENT_LEAN,logical_core=LEAN)


def bind_prior(ctx,root):
    folder=root/"tw26c32"
    doc=ctx.inspector.doc
    names=(".json","-audit.json","-extra.json","-coverage.json","-http-exit","-coverage-exit")
    files={TAG+suffix:blob(folder/(TAG+suffix)) for suffix in names}
    pins={name:sha(raw) for name,raw in files.items()}
    check(pins[TAG+"-coverage.json"]==PRIOR,"prior coverage SHA")
    general,live,direct,cov,http_exit,coverage_exit=map(json.loads,files.values())
    name=live["owner"]
    check(name.startswith(TAG+".") and Path(name).name==name and ctx.scope==root.parent and
          name==cov["owner"]==direct["owner"] and cov["mode"]==live["mode"]==direct["mode"]=="verify"
          and live["pins"]==SITE and live["true_same_input_check"] is True,"prior identity")
    check(coverage_exit==0 and http_exit==(0 if general["exact_streams"]==34 else 2) and
          cov["projection_sha256"]==pins[TAG+"-audit.json"] and
          cov["direct_sha256"]==pins[TAG+"-extra.json"] and
          live["report_sha256"]==pins[TAG+".json"],"prior HTTP and coverage receipts")
    owner=ctx.scope/name
    check(owner.is_dir() and not owner.is_symlink(),"prior owner")
    s.free.obs.svc.closed(owner)
    auditor=base.q64.load(folder/"audit_live.py",doc["files"]["audit_live.py"])
    fresh=auditor.inspect(owner,general)
    fresh.update(owner=name,report_sha256=pins[TAG+".json"])
    check(json.loads(json.dumps(fresh))==live,"projection verification changed")
    rebuilt=ctx.inspector.gen.coverage(doc,owner,folder/(TAG+"-audit.json"),folder/(TAG+"-extra.json"))
    check(json.loads(json.dumps(rebuilt))==cov,"prior coverage changed")
    stats,_,calls,pairs=receipts(owner/"candidate"/"q38_weave","verify")
    n=len(calls)
    selected=sorted({r["n"] for r in calls})
    inputs=sum(r["input_checks"] for r in calls)*4
    check(all(cov[k]==v for k,v in stats.items() if k!="unique_shape_layers")
          and cov["verified_calls"]==cov["direct_calls"]>0
          and selected==live["selected_rows"] and n==live["eligible_steps"]
          and inputs==live["boundary_checks"]==n*4*189,"prior coverage drift")
    ctx.prior=dict(owner=name,manifest_sha256=STACK,files=pins,core_sha256=LEAN,
                   selected_rows=selected,verified_steps=n,verified_shape_layers=len(pairs),
                   verified_direct=stats["verified_calls"],same_input_checks=live["boundary_checks"],
                   actual_input_checks=inputs,prior_free_http_exact=general["exact_streams"],
                   prior_free_measured_exact=general["measured_exact"],verification_only=True)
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
    report["gates"]["logical_core"]=(tw["core_sha256"]==ctx.prior["core_sha256"]==
        ctx.rendered["tw_lean.py"]==LEAN and tw["first_hit_only"])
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
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit requires --owner")
    helpers=opt.helpers.resolve(strict=True)
    ctx,arm=setup(helpers)
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        out=dict(plan_only=True,length=ctx.length,role="Bobs",binding=ctx.binding,
                 plugins=plan["plugin_hashes"],env=plan["plugin_env"],launcher=plan["launcher_sha"],
                 verification_required_at_run=True,verification_tag=TAG,formal=False)
    else:
        bind_prior(ctx,helpers.parent)
        if opt.action=="run":
            run(ctx)
            raise SystemExit(0)
        out=compare(ctx,arm,opt.owner.resolve(strict=True))
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if not out.get("replay_exact",True):
        raise SystemExit(2)
