"""Single native order control for the actual S26 Q32 wheel source.

Inputs to the observer are a permutation of prompt hashes only. Independent
generation, no answer, measured packet width, draft or state is replayed.
No formal timing, no replacement of the original free result.
"""
import json
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import native135 as prior
from native135 import n, w, check, private, digest
import wheel150 as release

HERE=Path(__file__).resolve().parent
PARENT=release.SITES[32][0]
MEASURE=w.RUNS["M26"]
WHEEL="116e451275a13d428d432ca9e2c525fcfaf3251c969cc64efb4655f58d0c89e1"
SPLITS={"request-%02d"%i:pos for i,pos in (
    (0,229),(10,184),(12,304),(13,30),(20,280),(21,208),(23,491),(25,328),(26,160),(30,184))}
expected=private(n.NATIVE.expected,__file__=__file__)
inspect=private(n.NATIVE.inspect,expected=expected)
source=NS(**dict(vars(w),B=MEASURE))
build=private(prior.prepare,w=source,HOME=HERE,PARENT=PARENT)
prove=private(prior.plan,w=source,expected=expected)


def prepare(d):
    check(MEASURE[0]==PARENT+"/candidate","S26 service")
    entry,files=release.payload(d,32)
    data=release.wheel(files,32)
    wheel=d/"tw150-plugins.Aw2IJh4X/wheels/q38_weave-0.1-32-py3-none-any.whl"
    check(release.checked(wheel,WHEEL)==data,"package")
    fc=n.OBS.fc
    report,rows=w.arm(fc,d,MEASURE,False)
    check(report["http_order_fits"] and report["steps"]==329,"infeasible order")
    ctx=build(d)
    check(ctx.binding["source"]==PARENT and ctx.binding["source_inventory"]==MEASURE[1] and
          entry["plugin_env"]["Q38_WEAVE_MODE"]=="measure","source binding")
    ctx.binding.update(archive=WHEEL,feasible_order=True,unique_starts=report["unique_start_bound"],
                       control="S152-native-for-S26",ordering_method_calibration=ctx.binding.pop("report"))
    a=w.f.old.streams(fc,d.parent/w.RUNS["A"][0],w.RUNS["A"][1])
    b=w.f.old.streams(fc,d.parent/MEASURE[0],MEASURE[1])
    check(w.f.pair(a,b)["first_differences"]==SPLITS,"original rejection changed")
    for k in w.f.MEASURED:
        check(rows[k]["ids"]==b[k],"SSE")
    return ctx,a,b


def assess(a,b,control):
    ab=w.f.pair(a,b)
    ac=w.f.pair(a,control)
    bc=w.f.pair(b,control)
    check(ab["first_differences"]==SPLITS,"free rejection")
    return dict(original=ab,control_vs_A=ac,B_vs_control=bc,identical_outputs=b==control,
                same_splits=ac["first_differences"]==SPLITS,
                reproduced_512=sum(b[k]==control[k] for k in SPLITS),
                formal=False,lossless=False,free_pair=False,state_equivalence=False,
                timing_credit=False,raw_B_worker_trace=False)


def audit(d,ctx,a,b,owner):
    check(owner.parent==d.parent and owner.resolve(strict=True)==owner
          and owner.name.startswith("tw152-q32."),"native owner")
    arm=inspect(ctx,owner)
    check(n.s.nat.sequence(arm["layout"],ctx.keys)==ctx.keys,"actual order")
    c={k:row["ids"] for k,row in zip(w.f.KEYS,arm["rows"])}
    result=assess(a,b,c)
    fc=n.OBS.fc
    roots=(owner/"Aobs",d.parent/MEASURE[0])
    ga,gb=[w.f.geometry(fc,p) for p in roots]
    check(ga and gb,"geometry")
    same=0
    for k in w.f.MEASURED:
        widths=[]
        for p in roots:
            receipt=fc.read(p/"client"/k/"receipt.json")
            widths.append([len(e["token_ids"]) for e in receipt["events"] if e["token_ids"]])
        check(all(sum(z)==512 for z in widths),"output length")
        same+=widths[0]==widths[1]
    result.update(requested_order_observed=True,geometry=w.f.engine(ga,gb),
                  equal_geometry=ga==gb,equal_packet_widths=same)
    return result


if __name__=="__main__":
    mode,base,*args=sys.argv[1:]
    d=Path(base)
    ctx,a,b=prepare(d)
    plan=prove(ctx,d)
    check(mode in ("plan","run","audit") and len(args)==int(mode=="audit"),"arguments")
    if mode=="plan":
        print(json.dumps(plan,sort_keys=True))
    else:
        check(json.loads((HERE/"plan.json").read_bytes())==plan,"frozen plan")
        if mode=="run":
            private(n.base.run,expected=expected)(ctx,"Aobs")
        else:
            result=audit(d,ctx,a,b,Path(args[0]))
            print(json.dumps(result,sort_keys=True))
            if not (result["identical_outputs"] and result["same_splits"] and
                    result["equal_geometry"] and result["equal_packet_widths"]==32):
                raise SystemExit(2)
