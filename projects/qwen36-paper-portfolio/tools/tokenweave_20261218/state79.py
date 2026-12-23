"""S79. S62 B with unmodified target writes, one bounded GDN timing observer.
Reuse the sealed S60 A control and its strict transition checks. Never time a
formal pair with this observer. In particular do not reuse sampling steps for A.
"""
from pathlib import Path
import sys
import state62 as p
from state62 import s,f,check,private,encoded,digest
import observe79

HOME=Path(__file__).resolve().parent
RUNTIME={"ops/gdn.py":"5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
         "ops/gdn_attn_builder.py":"66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
         "device/device_op.py":"f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"}


def plan(helpers):
    check(HOME==p.HOME and digest(p.__file__)=="ca03aa0b025e892aa7fa3093460a01460d5a5799ed657f75bded61f61815db38"
          and digest(p.depth62.__file__)=="2f0323b4e992e3d9a64c8faf2d5dee7dc4066203c072a7e22a79acdb79d80d50",
          "S62 binding")
    orig,doc,a,left=p.plan(helpers)
    src=Path(p.os.environ["Q38_S62_ASCEND"])
    for name,pin in RUNTIME.items():
        check(digest(src/name)==pin,"GDN changes")
    before,_=s.expected(orig,Path("/plan/Bobs"),"Bobs",1)
    old=orig.mp.stage.__globals__["HERE"]
    native=(old/"tw_observe.py").read_bytes()
    base=(s.ROOT/"cache41_probe.py").read_bytes()
    check(native.endswith(base) and s.sha(native)==orig.rendered["tw_observe.py"],"S60 observer")
    live=native[:-len(base)]+observe79.render(base)
    compile(live,"<live79>","exec")
    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return f.NS(read_bytes=lambda:live)
            return old/key
    orig.mp=f.NS(stage=private(orig.mp.stage,HERE=Site()))
    orig.rendered=dict(orig.rendered,**{"tw_observe.py":s.sha(live)})
    pins={name:digest(HOME/name) for name in ("observe79.py","state79.py")}
    orig.sources42=dict(orig.sources42,**pins)
    after,_=s.expected(orig,Path("/plan/Bobs"),"Bobs",1)
    check(after["plugin_hashes"]==dict(before["plugin_hashes"],**{"tw_observe.py":s.sha(live)})
          and all(after[k]==before[k] for k in ("argv","plugin_env","ingress41"))
          and after["simultaneous"] is True,"only GDN probe allowed")
    doc.update(stage="S79",added=pins,source79=RUNTIME,before_sha=s.sha(native),
               rendered_sha=s.sha(live),full_plan=s.sha(encoded(after)))
    return orig,doc,a,left


def audit(ctx,doc,a,left,owner):
    result=base_audit(ctx,doc,a,left,owner)
    result["timing79"]=observe79.read(owner/"Bobs")
    return result


def base_audit(ctx,doc,a,left,owner):
    import re
    check(owner==owner.resolve(strict=True) and owner.parent==ctx.scope and
          re.fullmatch(r"tw79-fla\.[a-zA-Z0-9]{8}",owner.name) and
          (HOME/"start").read_bytes()==f.start(ctx,"Bobs",owner),"owner")
    inventory=HOME/"evidence"
    f.once(inventory,f.inventory(owner))
    f.check_list(owner,inventory,full=True)
    funcs=s.v.receipt_functions()
    b=private(f.observed,expected=s.expected,c=funcs)(ctx,owner,"Bobs")
    check([row["cached"] for row in b.arm["rows"]]==[0]+[16128]*33 and
          sum(step[1] for step in b.arm["steps"])==532480, "APC")
    path=owner/"Bobs"
    stats,_,_,_=funcs.receipts(path/"q38_weave","measure")
    weights=s.v.validate_weights(owner,stats)
    right=p.cache41.audit(path,b.arm)
    depth=p.depth62.audit(path,b.arm,right)
    raw=p.cache41.compare(left,right)
    pair=f.compare(a,b)
    focus=s.profile(a,b)
    first=p.first_by_layer(a,b,left,right)
    check(bool(first)==bool(raw["differences"]), "cache coverage")
    ok=(depth["ok"] is True and first is None and all(pair["gates"].values())
        and all(row["count"]==0 for row in focus.values()))
    return dict(plan=doc,owner=owner.name,cache=right["summary"],depth=depth,
                coverage=b.info["coverage"],resident=weights,inventory=digest(inventory),
                raw_comparison=raw,first_by_layer=first,comparison=pair,focus=focus,
                diagnostic_exit=0 if ok else 2,formal=False,numerical_gate_passed=False,
                timing_authorized=False,full_state_credit=False)


def main():
    import argparse
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("helpers",type=Path)
    parser.add_argument("owner",type=Path,nargs="?")
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner), "owner argument")
    ctx,doc,a,left=plan(args.helpers.resolve(strict=True))
    if args.action=="plan":
        print(encoded(doc).decode(),end="")
        return 0
    check((HOME/"plan.json").read_bytes()==encoded(doc),"changed plan")
    if args.action=="run":
        owner=ctx.h.owner_dir()
        check(owner.name.startswith("tw79-fla."),"lease")
        with (HOME/"start").open("xb") as file:
            file.write(f.start(ctx,"Bobs",owner))
        private(f.base.run,expected=s.expected)(ctx,"Bobs")
        return 0
    result=audit(ctx,doc,a,left,args.owner)
    print(encoded(result).decode(),end="")
    return result["diagnostic_exit"]


if __name__=="__main__":
    sys.exit(main())
