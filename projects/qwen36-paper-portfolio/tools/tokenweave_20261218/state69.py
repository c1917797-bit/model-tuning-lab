"""S69. Observe two attention boundaries in the free Q32 state diagnostic.

S64 cannot distinguish a different logical cache, query or mask from
different outputs at the two upstream attention calls. Keep its original
BA order, model invocation, cache gates and role-specific S42 transport.
No data movement off host, performance credit or numerical waiver.
"""
from pathlib import Path
import sys
import state64 as prior64
import read69
import tap69
import state60 as s
import state62 as b
import depth62
import row64
from state60 import f, check, digest, encoded, private, once

ROOT = Path(__file__).resolve().parent
STAGES = {"Aobs":"tw69-f1a", "Bobs":"tw69-f1b"}
PINS = dict(prior64.PINS, **{
    "state64.py":"02f29889520cab0fc5d8aee79a410979efdd9ea558be3663bda396a5026b321c",
    "row64.py":"204ff9568939108f5956dec5a4a038314c0e49f6b8625609d7746139e1f2377d",
    "compare64.py":"8db7239b0965de70439ae384f383d276e699e5e00a16196c69db44906d2e4930",
})
ASCEND = Path("/home/chicaihong/ascend/vllm-ascend030-runtime.ZmIQP1Jk/rootfs/vllm-workspace/vllm-ascend/vllm_ascend")
PROBE = "8bb7bdc2ac9d59e54a1a244242956fbd2f1067acd506613f35c03e93b0e0d28d"
expected = private(s.expected, __file__=__file__)


def materialize(d):
    check(ROOT == s.ROOT == s.v.ROOT and ROOT.parent == d and
          all(Path(k.__file__).resolve().parent == ROOT
              for k in (s,b,s.v,s.v.p,b.cache41,depth62,row64,prior64,tap69,read69)), "reader tree")
    for name,pin in PINS.items():
        check(not (ROOT/name).is_symlink() and digest(ROOT/name)==pin,"source drift "+name)
    for name,pin in b.RUNTIME.items():
        check(not (ASCEND/name).is_symlink() and digest(ASCEND/name)==pin,"runtime drift "+name)
    parent = d/"tw60-state.9idZHFgG"
    source = s.v.p.read(parent/"cache41_probe.py",PROBE)
    payload = row64.render(source)
    check(s.sha(payload)==tap69.S64=="de3f5f4e2f21d57c70d48eeaee1492cca134771ba633c246bd58f27ac2a90cd0",
          "unverified S64 probe")
    payload = tap69.render(payload)
    compile(payload,"<attention69>","exec")
    once(ROOT/"cache41_probe.py",payload)
    return {k:digest(ROOT/k) for k in (*PINS, "cache41_probe.py", "state69.py",
                                      "tap69.py", "read69.py")}


def pair(helpers):
    configure = private(s.configure,materialize=materialize)
    plan = private(s.plan,expected=expected)
    ctx,entries = private(s.pair,configure=configure,plan=plan,STAGES=STAGES)(helpers)
    parent=helpers.parent/"tw64-row.m7Tzym6M"
    check(digest(parent/"plan.json")=="dc881a848134f32801bd26029ed32dcb606a60e134db70318f74e50dc96fc239",
          "S64 entry plan")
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
    evidence=read69.audit(owner/role,view.arm,data,rows)
    summary.update(depth=depth,row_checks=rows["summary"],tap69=evidence["summary"])
    return view,data,summary,rows,evidence


def audit(helpers,ctx,role,owner):
    import compare64
    current,data,report,rows,taps=reopen(ctx[role],owner,role)
    ok=report["depth"]["ok"] is True
    if role=="Bobs":
        stamp=f.read(ROOT/"Aobs.start")
        a,left,control,prior,control_taps=reopen(ctx["Aobs"],owner.parent/stamp["owner"],"Aobs")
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
        boundaries=read69.compare(control_taps,taps)
        report.update(native=control,comparison=comparison,focus=profile,raw=caches,
                      first_by_layer=transition,rows=summary,boundaries=boundaries)
        ok=(ok and control["depth"]["ok"] and not transition
            and all(comparison["gates"].values()) and not any(p["count"] for p in profile.values())
            and summary.get("exact") is True and boundaries.get("exact") is True)
    report.update(diagnostic_exit=0 if ok else 2,timing_authorized=False,
                  numerical_gate_passed=False,full_state_credit=False,formal=False)
    return report


def main():
    return private(prior64.main, pair=pair, audit=audit, STAGES=STAGES, expected=expected,
                   ROOT=ROOT, __doc__=__doc__, __file__=__file__)()


if __name__=="__main__":
    sys.exit(main())
