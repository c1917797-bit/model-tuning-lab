"""One free diagnostic B using the S42 transport. No formal or timing credit.

Use prior S42 observations only after B closes. No historical token, order,
shape decision or output is made available to a forward call.
"""
import argparse
from pathlib import Path
from types import SimpleNamespace as NS

import check_free47 as old
import free42 as f
from free42 import check, digest, encoded, once, private, q, sha
import lse52

ROOT = Path(__file__).resolve().parent
A_SEAL = "39f7208919b0989c22cec78091e74ce4bf1b2c84fefe60565fc4b990ee7c2f22"
B_SEAL = "4ae3f03cf07b21913df9779e6bcfdf1c2c8d60227d3d4c053095ad4ace2751e1"


def transformed(prompt):
    body = q.render(prompt)
    extended = lse52.render(body)
    check(isinstance(extended,bytes) and extended != body,"missing extension")
    compile(extended,"<lse52>","exec")
    return extended


def setup(helpers):
    d = helpers.parent
    check(d == ROOT.parent and f.HERE==d/old.N and ROOT != f.HERE, "helper locations")
    check(digest(f.HERE/"launch.sha256")==old.LAUNCH
          and digest(f.__file__)==old.READERS["free42.py"]
          and digest(old.__file__)=="4849581d13424977e078137dab3e4398dee8831f9fa26e4a93b127f10b361834"
          and Path(lse52.__file__).resolve()==ROOT/"lse52.py", "source identity")
    f.check_list(f.HERE, f.HERE/"launch.sha256", full=False)
    check(digest(f.path("Aobs","seal"))==A_SEAL and digest(f.path("Bobs","seal"))==B_SEAL,
          "previous seals")
    module = NS(**dict(vars(q),setup=private(q.setup,render=transformed)))
    ctx = private(f.setup,q=module)(helpers,"Bobs")
    ctx.sources42.update({"free52.py":digest(__file__),"lse52.py":digest(lse52.__file__)})
    check(ctx.rendered["tw_observe.py"]==sha(transformed(ctx.prompt)), "wrong observer")
    return ctx


expected = private(f.expected,__file__=__file__)
read = private(f.observed,expected=expected)


def frozen(ctx):
    plan,_ = expected(ctx,Path("/plan/Bobs"),"Bobs",1)
    original = f.read(f.HERE/"Bobs-plan.json")
    pins = dict(original["plugins"], **{"tw_observe.py":sha(transformed(ctx.prompt))})
    check(original["plugins"]["tw_observe.py"]==sha(q.render(ctx.prompt))
          and pins==plan["plugin_hashes"] and original["env"]==plan["plugin_env"]
          and original["prior"]==ctx.prior and original["ingress41"]==plan["ingress41"],
          "changed S42 controls")
    return dict(plan_only=True,arm="Bobs",sources=ctx.sources42,plugins=pins,env=plan["plugin_env"],
                launcher=plan["launcher_sha"],prior=ctx.prior,ingress41=plan["ingress41"],
                diagnostic_only=True,formal=False,free_admission=True,prior_lse_verification=False)


def audit(helpers, ctx, owner):
    check(owner.parent==ctx.scope and owner.name.startswith("tw52-")
          and (ROOT/"start").read_bytes()==f.start(ctx,"Bobs",owner),"owner")
    once(ROOT/"evidence",f.inventory(owner))
    f.check_list(owner,ROOT/"evidence",full=True)
    view = read(ctx,owner,"Bobs")
    extension = lse52.extract(ctx,owner,view.arm,view.focus)
    mod,g,n,a,b,prior_ctx,_,pins = old.reopen(helpers)
    check(mod is f and ctx.prompts==prior_ctx.prompts and ctx.prior==prior_ctx.prior
          and ctx.env_sha==prior_ctx.env_sha, "changed input, prior or environment")
    report = f.verdict(a,view)
    native = old.summarize(f,g,n,a,view,ctx.prompts,ctx.prior,report)
    previous = f.compare(b,view)
    return dict(native=native,previous_B=previous,extension=extension,prior_files=pins,
                stage="S52",formal=False,lossless_credit=False,timing_authorized=False,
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
        check(owner.name.startswith("tw52-"),"unexpected owner")
        with (ROOT/"start").open("xb") as fd:
            fd.write(f.start(ctx,"Bobs",owner))
        private(f.base.run,expected=expected)(ctx,"Bobs")
        return
    result = audit(helpers,ctx,args.owner.resolve(strict=True))
    print(encoded(result).decode(),end="")
    if not result["extension"]["complete"]:
        return 2
    return result["native"]["diagnostic_exit"]


if __name__=="__main__":
    raise SystemExit(main())
