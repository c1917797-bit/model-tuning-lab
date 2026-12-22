"""S64. Same S60/S62 diagnostic, plus CPU digests of request-aligned active writes.

All bytes remain on the host. A is newly observed because a whole-batch
digest cannot identify a request, a state row or an uncommitted draft.
"""
import argparse
from pathlib import Path
import sys

import state60 as s
import state62 as b
import depth62
import row64
from state60 import f, check, digest, encoded, private, once

ROOT = Path(__file__).resolve().parent
STAGES = {"Aobs":"tw64-r1a", "Bobs":"tw64-r1b"}
PINS = {
    "state60.py":"82cb0c8f30f28f7a82b3d83cbb123c0c8c0babf355497b66b1bfd6d762e61e78",
    "cache41.py":"5b2eed9061b98ce6e3ec99573f5b3a278ca31cfe51d94e9323a5aa0e3821560c",
    "free59.py":"96d3ff84f177f0742eb491bcd33b6b035554da3d87c73ff6a56cff01d23eb67d",
    "port58.py":"96498642dbccf76e1ccdfc76645e0857c42d06dcb0b07d846d47421e40cab343",
    "state62.py":"ca03aa0b025e892aa7fa3093460a01460d5a5799ed657f75bded61f61815db38",
    "depth62.py":"2f0323b4e992e3d9a64c8faf2d5dee7dc4066203c072a7e22a79acdb79d80d50"
}
PROBE = "8bb7bdc2ac9d59e54a1a244242956fbd2f1067acd506613f35c03e93b0e0d28d"
expected = private(s.expected, __file__=__file__)


def materialize(d):
    check(ROOT == s.ROOT == s.v.ROOT and ROOT.parent == d and
          all(Path(k.__file__).resolve().parent == ROOT
              for k in (s,b,s.v,s.v.p,b.cache41,depth62,row64)), "reader tree")
    for name,pin in PINS.items():
        check(not (ROOT/name).is_symlink() and digest(ROOT/name)==pin,"source drift "+name)
    parent = d/"tw60-state.9idZHFgG"
    source = s.v.p.read(parent/"cache41_probe.py",PROBE)
    payload = row64.render(source)
    check(source!=payload, "needs row inventory")
    compile(payload,"<row64>","exec")
    once(ROOT/"cache41_probe.py",payload)
    return {k:digest(ROOT/k) for k in ("cache41_probe.py","cache41.py","state64.py",
                                          "row64.py","compare64.py","depth62.py","state62.py")}


def pair(helpers):
    configure = private(s.configure,materialize=materialize)
    plan = private(s.plan,expected=expected)
    ctx,entries = private(s.pair,configure=configure,plan=plan,STAGES=STAGES)(helpers)
    parent=helpers.parent/"tw60-state.9idZHFgG"
    check(digest(parent/"plan.json")=="45f38a434885b28b7cecd3b3a63d562126559625583ea9d970fee8e3bb3fed97",
          "S60 entry plan")
    for role,old in f.read(parent/"plan.json").items():
        new=entries[role]
        check(new["argv"]==old["argv"] and new["plugin_env"]==old["plugin_env"]
              and new["plugin_hashes"]==dict(old["plugin_hashes"],
                                             **{"tw_observe.py":new["plugin_hashes"]["tw_observe.py"]})
              and new["plugin_hashes"]["tw_observe.py"]!=old["plugin_hashes"]["tw_observe.py"]
              and new["launcher_sha"]==digest(__file__), "observer-only change")
    return ctx,entries


def reopen(context,owner,role):
    import compare64
    check(Path(compare64.__file__).resolve()==ROOT/"compare64.py","row reader")
    view,data,summary=private(s.reopen,expected=expected,STAGES=STAGES)(context,owner,role)
    depth=depth62.audit(owner/role,view.arm,data)
    names={f.OBS.token_hash(row):name for row,name in zip(context.prompts,f.KEYS,strict=True)}
    check(len(names)==34,"prompt identity")
    rows=compare64.audit(owner/role,view.arm,data,names)
    summary.update(depth=depth,row_checks=rows["summary"])
    return view,data,summary,rows


def audit(helpers,ctx,role,owner):
    import compare64
    current,data,report,rows=reopen(ctx[role],owner,role)
    ok=report["depth"]["ok"] is True
    if role=="Bobs":
        stamp=f.read(ROOT/"Aobs.start")
        a,left,control,prior=reopen(ctx["Aobs"],owner.parent/stamp["owner"],"Aobs")
        saved=f.read(ROOT/"Aobs.json")
        check(all(encoded(saved[k])==encoded(v) for k,v in control.items())
              and saved["diagnostic_exit"]==0 and (ROOT/"Aobs.exit").read_bytes()==b"0\n",
              "native proof")
        comparison=f.compare(a,current)
        profile=s.profile(a,current)
        caches=b.cache41.compare(left,data)
        transition=b.first_by_layer(a,current,left,data)
        check(bool(transition)==bool(caches["differences"]), "cache comparison")
        summary=compare64.compare(prior,rows)
        report.update(native=control,comparison=comparison,focus=profile,raw=caches,
                      first_by_layer=transition,rows=summary)
        ok=(ok and control["depth"]["ok"] and not transition
            and all(comparison["gates"].values()) and not any(p["count"] for p in profile.values())
            and summary.get("exact") is True)
    report.update(diagnostic_exit=0 if ok else 2,timing_authorized=False,
                  numerical_gate_passed=False,full_state_credit=False,formal=False)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    parser.add_argument("action",choices=("plan","run","audit"))
    parser.add_argument("helpers",type=Path)
    parser.add_argument("role",choices=STAGES,nargs="?")
    parser.add_argument("owner",type=Path,nargs="?")
    args=parser.parse_args()
    check((args.action=="audit")==bool(args.owner) and (args.action=="plan")==bool(not args.role),
          "arguments")
    helpers=args.helpers.resolve(strict=True)
    contexts,plans=pair(helpers)
    if args.action=="plan":
        print(encoded(plans).decode(),end="")
        return 0
    check((ROOT/"plan.json").read_bytes()==encoded(plans),"plan drift")
    role=args.role
    if args.action=="run":
        ctx=contexts[role]
        owner=ctx.h.owner_dir()
        check(owner.name.startswith(STAGES[role]+"."),"wrong lease")
        if role=="Bobs":
            prior=f.read(ROOT/"Aobs.json")
            check((ROOT/"Aobs.exit").read_bytes()==b"0\n" and prior["diagnostic_exit"]==0
                  and prior["depth"]["ok"] is True,"A required")
        with (ROOT/(role+".start")).open("xb") as out:
            out.write(f.start(ctx,role,owner))
        private(f.base.run,expected=expected)(ctx,role)
        return 0
    result=audit(helpers,contexts,role,args.owner)
    print(encoded(result).decode(),end="")
    return result["diagnostic_exit"]


if __name__=="__main__":
    sys.exit(main())
