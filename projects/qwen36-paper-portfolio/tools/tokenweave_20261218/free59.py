"""S59. Free Q32 state diagnostic for the S58 site with the S42 transport.

Only B runs. The sealed matched A and older B observations are opened during
audit. All production modules, inputs, BA order and thresholds stay fixed.
"""
import argparse
import inspect
import json
from pathlib import Path
from types import SimpleNamespace as NS

import check_free47 as old
import free42 as f
from free42 import check, digest, encoded, once, private, q, sha, s, c
import port58 as p

ROOT = Path(__file__).resolve().parent
A_SEAL = "39f7208919b0989c22cec78091e74ce4bf1b2c84fefe60565fc4b990ee7c2f22"
B_SEAL = "4ae3f03cf07b21913df9779e6bcfdf1c2c8d60227d3d4c053095ad4ace2751e1"


DEPLOY="tw58c32.DAdgzDy0"
MANIFEST="57654bb2a806f8b9f81b32fd7475ce170c46e67119eec593ca6a7a6ab146d1f3"
COVER="03535a7865a284ad27120f16388c2e73d32e0242eda173881fbfad202754cca3"
PACK="96498642dbccf76e1ccdfc76645e0857c42d06dcb0b07d846d47421e40cab343"
TAG="tw58-v1"
OWNER="tw58-v1.F6NcRVMw"


def receipt_functions():
    raw=private(s.receipts,SITE=p.SITE)
    events=private(c.receipts,_receipts=raw)
    return NS(SITE=p.SITE,PRIOR=COVER,receipts=events,
              workers=private(c.workers,SITE=p.SITE,receipts=events),
              check_direct=private(s.check_direct,receipts=events))


def load_current(ctx,d):
    site=d/DEPLOY
    parent=d/"tw26c32"
    doc=p.deploy(parent,site)
    check(doc["manifest_sha256"]==MANIFEST and
          p.SITE==dict(c.SITE,**{"tw_live.py":p.LIVE}) and p.LIVE!=c.SITE["tw_live.py"],
          "resident-only change")
    owner=d.parent/OWNER
    f.closed(owner)
    check(digest(site/(OWNER+".evidence"))==
          "4ad04dc83c134b3cc9b48775116e04a23cb3cb333274055c1dd5a99c0e715ef9","verify inventory")
    f.check_list(owner,site/(OWNER+".evidence"),full=True)
    suffix=[".json","-audit.json","-extra.json","-coverage.json","-http-exit","-coverage-exit"]
    files={TAG+k:p.read(site/(TAG+k)) for k in suffix}
    pins={k:sha(v) for k,v in files.items()}
    check(pins[TAG+"-coverage.json"]==COVER and pins[TAG+".json"]==
          "17da8f1d31009ee4121cf68ac8112595fbf5339d826472c15eb2211becdef2cf","S58 reports")
    h,live,vtc,cov,http,coverage=map(json.loads,files.values())
    rebuilt=p.coverage(parent,site,owner,site/(TAG+"-audit.json"),site/(TAG+"-extra.json"))
    check(coverage==0 and http==2 and h["measured_exact"]==19 and h["exact_streams"]==21
          and live["report_sha256"]==pins[TAG+".json"] and live["true_same_input_check"] is True
          and vtc["owner"]==live["owner"]==cov["owner"]==OWNER and live["pins"]==p.SITE
          and json.loads(json.dumps(rebuilt))==cov and cov["mode"]=="verify"
          and cov["exact_roundtrips"]==692 and cov["completed_steps"]==70,
          "S58 proof")
    stats,_,calls,pairs=receipt_functions().receipts(owner/"candidate/q38_weave","verify")
    selected=sorted({r["n"] for r in calls})
    inputs=sum(r["input_checks"] for r in calls)*4
    check(all(cov[k]==v for k,v in stats.items() if k!="unique_shape_layers")
          and cov["verified_calls"]==cov["direct_calls"]==13440
          and selected==live["selected_rows"] and len(calls)==live["eligible_steps"]==68
          and inputs==live["boundary_checks"]==51408,"S58 call coverage")
    ctx.prior=dict(owner=OWNER,manifest_sha256=MANIFEST,files=pins,core_sha256=c.LEAN,
                   selected_rows=selected,verified_steps=len(calls),verified_shape_layers=len(pairs),
                   verified_direct=stats["verified_calls"],same_input_checks=live["boundary_checks"],
                   actual_input_checks=inputs,prior_free_http_exact=h["exact_streams"],
                   prior_free_measured_exact=h["measured_exact"],verification_only=True)
    ctx.covered=pairs
    bundle=ctx.mp.stage.__globals__["HERE"]
    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return bundle/key
            check(key in p.SITE and digest(site/key)==p.SITE[key],"site source")
            return site/key
    ctx.rendered=dict(ctx.rendered,**{"tw_live.py":p.LIVE})
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))


def setup(helpers):
    d=helpers.parent
    check(d==ROOT.parent and f.HERE==d/old.N and ROOT!=f.HERE,"locations")
    check(digest(f.HERE/"launch.sha256")==old.LAUNCH and digest(f.__file__)==old.READERS["free42.py"]
          and digest(old.__file__)=="4849581d13424977e078137dab3e4398dee8831f9fa26e4a93b127f10b361834"
          and digest(p.__file__)==PACK and Path(p.__file__).resolve()==ROOT/"port58.py","source identity")
    f.check_list(f.HERE,f.HERE/"launch.sha256",full=False)
    check(digest(f.path("Aobs","seal"))==A_SEAL and digest(f.path("Bobs","seal"))==B_SEAL,
          "S42 seals")
    ctx=f.setup(helpers,"Bobs")
    ctx.parent_proof=ctx.prior
    load_current(ctx,d)
    ctx.sources42.update({"free59.py":digest(__file__),"port58.py":PACK})
    return ctx


expected=private(f.expected,__file__=__file__)


def frozen(ctx):
    plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
    original=f.read(f.HERE/"Bobs-plan.json")
    pins=dict(original["plugins"],**{"tw_live.py":p.LIVE})
    check(original["plugins"]["tw_live.py"]==p.OLDLIVE and pins==plan["plugin_hashes"]
          and original["env"]==plan["plugin_env"] and sha(q.render(ctx.prompt))==pins["tw_observe.py"]
          and original["prior"]==ctx.parent_proof and original["ingress41"]==plan["ingress41"],
          "changed controls")
    return dict(plan_only=True,arm="Bobs",sources=ctx.sources42,plugins=pins,env=plan["plugin_env"],
                launcher=plan["launcher_sha"],prior=ctx.prior,ingress41=plan["ingress41"],
                diagnostic_only=True,formal=False,free_admission=True)


def validate_weights(owner,stats):
    # Reuse the exact receipt reader with a Bobs path, never aliasing an owner.
    mark='folder(owner)/"candidate"'
    source=inspect.getsource(p.resident)
    check(source.count(mark)==1 and digest(p.__file__)==PACK,"reader drift")
    body=source.replace(mark,'folder(owner)/"Bobs"')
    namespace=dict(vars(p))
    exec(compile(body,"<port58.Bobs>","exec"),namespace)
    ranks=namespace["resident"](owner,stats["pids"],"measure",
              p.read(owner/"Bobs/site/tw_live.py",p.LIVE))
    check(len(ranks)==4 and sum(x["exact_roundtrips"] for x in ranks)==692,"weight coverage")
    return ranks


def audit(helpers,ctx,owner):
    check(owner.parent==ctx.scope and owner.name.startswith("tw59-")
          and (ROOT/"start").read_bytes()==f.start(ctx,"Bobs",owner),"owner")
    once(ROOT/"evidence",f.inventory(owner))
    f.check_list(owner,ROOT/"evidence",full=True)
    funcs=receipt_functions()
    view=private(f.observed,expected=expected,c=funcs)(ctx,owner,"Bobs")
    stats,_,_,_=funcs.receipts(owner/"Bobs/q38_weave","measure")
    ranks=validate_weights(owner,stats)
    mod,g,n,a,b,prior_ctx,_,pins=old.reopen(helpers)
    check(mod is f and ctx.prompts==prior_ctx.prompts and ctx.parent_proof==prior_ctx.prior
          and ctx.env_sha==prior_ctx.env_sha,"changed input, prior or environment")
    report=f.verdict(a,view)
    native=old.summarize(f,g,n,a,view,ctx.prompts,ctx.prior,report)
    previous=f.compare(b,view)
    return dict(native=native,previous_B=previous,resident=ranks,prior_files=pins,
                stage="S59",formal=False,lossless_credit=False,timing_authorized=False,
                numerical_gate_passed=False,free=True,causal_attribution=False,
                owner=owner.name,launch=digest(ROOT/"start"),inventory=digest(ROOT/"evidence"))


def main():
    parser = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("--helpers",required=True,type=Path)
    parser.add_argument("--owner",type=Path)
    args = parser.parse_args()
    check((args.action=="audit")==bool(args.owner) and not args.helpers.is_symlink()
          and not (args.owner and args.owner.is_symlink()),"expected audit owner only")
    helpers = args.helpers.resolve(strict=True)
    ctx = setup(helpers)
    plan = frozen(ctx)
    if args.action=="plan":
        print(encoded(plan).decode(),end="")
        return
    check(encoded(plan)==(ROOT/"plan.json").read_bytes(), "changed plan")
    if args.action=="run":
        owner = ctx.h.owner_dir()
        check(owner.name.startswith("tw59-"),"unexpected owner")
        with (ROOT/"start").open("xb") as fd:
            fd.write(f.start(ctx,"Bobs",owner))
        private(f.base.run,expected=expected)(ctx,"Bobs")
        return
    result = audit(helpers,ctx,args.owner.resolve(strict=True))
    print(encoded(result).decode(),end="")
    return result["native"]["diagnostic_exit"]


if __name__=="__main__":
    raise SystemExit(main())
