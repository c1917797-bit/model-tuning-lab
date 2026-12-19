"""Isolate the KV capacity effect with a *new* A-only dry-run control.

Do not use the result to certify free scheduling or for performance.
"""
import argparse
import json
from pathlib import Path
import re
from types import SimpleNamespace
import audit_wave_depth as audit
import wave_depth_entry as entry
from q64_audit import check, digest

HERE = Path(__file__).resolve().parent
PIN = "193c114efd41a83119a4fe4070268eed4839dec32e1b8ff7dd3c112f9b093c2f"
MODULE = "tw_capacity.py"


class Sources(entry.Sources):
    def __truediv__(self,name):
        if name==MODULE:
            return HERE/name
        return super().__truediv__(name)


def spec(role,length):
    check(role=="Aobs" and length==65536,"capacity control is Q64 A only")
    check(digest(HERE/MODULE)==PIN,"capacity source drift")
    doc=entry.spec(role,length)
    doc["plugins"].append(dict(key="q38_capacity",module="tw_capacity",
                               files=[MODULE],env={"Q38_CAPACITY_CONTROL":"1"}))
    return doc


def configure(ctx):
    ctx.mp = SimpleNamespace(stage=entry.private(ctx.mp.stage,HERE=Sources(ctx.variant)))
    return ctx


def expected(ctx,root,role,port):
    render=entry.private(entry.base.expected,spec=spec,SOURCES={**entry.wave.PINS,MODULE:PIN,
                                     "tw_capture.py":ctx.variant_pins["tw_capture.py"]},
                         __file__=__file__)
    plan,files=render(ctx,root,role,port)
    initial,_=entry.expected(ctx,root,role,port)
    for k in ("argv","base_env_sha","pins","baseline","window_sha","mp_sha"):
        check(initial[k]==plan[k],"launch drift "+k)
    check(plan["spec"]["plugins"][:-1]==initial["spec"]["plugins"] and
          plan["plugin_hashes"]=={**initial["plugin_hashes"],MODULE:PIN} and
          "Q38_WEAVE_MODE" not in plan["plugin_env"], "control contamination")
    plan.update(workspace=audit.RESERVE,capacity_control=True)
    return plan,files


run=entry.private(entry.base.run,expected=expected)


def reserve(log,role):
    check(role=="Aobs" and "weave-stream-workspace" not in log,"unexpected algorithm")
    values=[int(x) for x in re.findall(r"native-capacity-control\s+(\d+)",log)]
    check(values and set(values)=={audit.RESERVE},"wrong native workspace")
    return dict(observed=values,expected_bytes=audit.RESERVE)


def capacity(log):
    sizes={int(x.replace(",","")) for x in re.findall(r"NPU KV cache size:\s+([0-9,]+) tokens",log)}
    check(len(sizes)==1 and min(sizes)>0, "missing or conflicting engine capacity")
    return sizes.pop()


def pool(owner,role):
    return capacity("\n".join((owner/role/f"server.{k}").read_text(errors="replace")
                              for k in ("stdout","stderr")))


def pair(ctx,aowner,bowner,verified):
    control=SimpleNamespace(private=entry.private,expected=expected,q64=entry.q64,
                            COMMON=entry.COMMON,TW=entry.TW)
    bind=entry.private(audit.bind_arm,entry=control)
    inspect=entry.private(audit.audit,bind_arm=bind,reserve=reserve)
    a=inspect(ctx,aowner,"Aobs")
    b=audit.audit(ctx,bowner,"Bobs")
    cov=audit.proof(ctx,verified)
    pools=[pool(aowner,"Aobs"),pool(bowner,"Bobs")]
    missing=sorted(set(b["summary"]["geometry"]["eligible_rows"])-set(cov["checked_rows"]))
    return dict(length=65536,output=512,bs=32,Aobs=a["summary"],Bobs=b["summary"],
                comparison=audit.compare(a,b,True),prior_boundaries=cov,
                rows_without_prior_coverage=missing,capacity_tokens=pools,capacity_match=pools[0]==pools[1],
                server_admission_changed=True,native_profile_changed=True,native_free_scheduling=False,
                formal_performance=False,numerical_gate_passed=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    entry.options(parser)
    for name in ("aobs","bobs","verified"):
        parser.add_argument("--"+name,type=Path)
    args=parser.parse_args()
    ctx=configure(entry.setup(args.helpers,args.length,args.frozen))
    if args.action=="plan":
        plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        result=dict(files=plan["plugin_hashes"],workspace=audit.RESERVE)
    elif args.action=="run":
        check(not any((args.aobs,args.bobs,args.verified)),"unexpected replay")
        run(ctx,"Aobs")
        return
    else:
        check(all((args.aobs,args.bobs,args.verified)),"missing comparison owners")
        result=pair(ctx,args.aobs,args.bobs,args.verified)
    print(json.dumps(result,sort_keys=True,allow_nan=False))


if __name__=="__main__":
    main()
