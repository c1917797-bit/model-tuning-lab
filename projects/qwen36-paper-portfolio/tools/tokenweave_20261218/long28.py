"""Q64 ordered diagnostic. Attach only the gated layout loader to the
guarded long26 service, retain its independent native and every event gate.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import long26_order as old
import pack_live28 as z
from long26_order import base,private,check,sha,digest,p

HERE=Path(__file__).resolve().parent
PINS={"pack28.py":z.PINS["pack28.py"],
      "pack_live28.py":"536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c",
      "long26_order.py":"33f4177574a6d5908200490df5e920e8bef6a7859d2d7a29eb0dfcd15a3c81a1"}
PRIOR="e1062a0b4622f2c11cd988fa8cabb896856dda9516f854d35be4551eb48bf42e"


def render(source):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"source drift "+k)
    observer=p.render(source)
    check(sha(observer)==p.OBSERVER and b"_pack_assert28" not in observer,
          "Q64 observer drift")
    pack=p.blob(HERE/"pack28.py")
    headers=b"\n\ndef _pack_assert28(ok,why):\n    if not ok:\n        raise RuntimeError(why)\n"
    body=observer+headers+f"\n_PACK28_SHA={sha(pack)!r}\n_PACK28_SRC={pack!r}\n".encode()+z.LIVE.replace(
        "_check21","_pack_assert28").encode()
    compile(body,"<tw_observe.long28>","exec")
    return body


def setup(h,frozen):
    ctx,arm,receipts=old.setup(h,frozen,PRIOR)
    check(ctx.prior["historical"]["ready"] and ctx.rendered["tw_observe.py"]==p.OBSERVER,
          "prior ND coverage")
    before=ctx.mp.stage.__globals__["HERE"]
    body=render(p.blob(HERE/"tw_observe.py"))
    class Bundle:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:body)
            return before/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Bundle()))
    ctx.rendered["tw_observe.py"]=sha(body)
    ctx.binding.update(variant="guarded_C_plus_gateup_NZ",registered_before_drafter=True,
                       pack_sources=PINS,observer=sha(body),prior_scope="ND control only")
    return ctx,arm,receipts


expected=private(old.expected,__file__=__file__)
run=private(old.run,_run=private(old._run,_run=private(base.run,expected=expected)))


def audit(ctx,owner,arm,receipts):
    check(owner.parent==ctx.scope and owner.name not in (old.old.RA,old.old.PB,ctx.prior["owner"]),
          "separate owner")
    observer=ctx.rendered["tw_observe.py"]
    current=NS(free=p.free,first_audit=private(p.first_audit,render=render),
               projection=private(p.projection,OBSERVER=observer))
    guarded=private(old.guarded,expected=expected,p=current)
    result=private(old.compare,guarded=guarded)(ctx,owner,arm,receipts)
    proof=z.receipts(owner/"Bobs",observer)
    result.update(pack_receipts=proof,exact_roundtrips=252,formal=False,formal_performance=False,
                  same_input_checks_on_packed_service=False,diagnostic_only=True,
                  prior=ctx.prior,binding=ctx.binding,length=65536,ordered_api_only=True,
                  free_pair=False,free_admission=False,numerical_credit_for_fallback=False,
                  numerical_gate_passed=False)
    return result


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--helpers",type=Path,required=True)
    cli.add_argument("--frozen",type=Path,required=True)
    cli.add_argument("--owner",type=Path)
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    ctx,arm,receipts=setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    if opt.action=="run":
        run(ctx)
        return
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        result=dict(role="Bobs",diagnostic_only=True,free_admission=False,
                    plugins=plan["plugin_hashes"],env=plan["plugin_env"],length=65536,
                    binding=ctx.binding,launcher=plan["launcher_sha"],formal=False)
    else:
        result=audit(ctx,opt.owner.resolve(strict=True),arm,receipts)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.owner and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
