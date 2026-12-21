"""Controlled Q32 real-stack diagnostic with a packed main trunk.
The frozen prior covers the original ND plugin. It does not validate NZ.
Use the same unmodified ordered native and the original event gates.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import cross26_order as c
import pack_live28 as z
from cross26_order import base,private,check,sha,digest

HERE=Path(__file__).resolve().parent
PINS={"pack28.py":z.PINS["pack28.py"],
      "pack_live28.py":"536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c",
      "cross26_order.py":"6b30cc796fd85fdc43bb484646d87266ae320fb7202bcb78e86d377d3a5b9e3b"}


def render():
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"source drift "+k)
    observer=c.blob(HERE/"tw_observe.py")
    check(sha(observer)==c.s.PINS["tw_observe.py"] and b"_check21" not in observer,
          "expected nonintervening sampler")
    pack=c.blob(HERE/"pack28.py")
    headers=b"\n\ndef _check21(ok,why):\n    if not ok:\n        raise RuntimeError(why)\n"
    body=observer+headers+f"\n_PACK28_SHA={sha(pack)!r}\n_PACK28_SRC={pack!r}\n".encode()+z.LIVE.encode()
    compile(body,"<tw_observe.stack28>","exec")
    return body


def setup(helpers):
    ctx,arm=c.setup(helpers)
    before=ctx.mp.stage.__globals__["HERE"]
    body=render()
    class Bundle:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:body)
            return before/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Bundle()))
    ctx.rendered["tw_observe.py"]=sha(body)
    ctx.binding.update(variant="three_piece_C_plus_gateup_NZ",registered_before_drafter=True,
                       pack_sources=PINS,observer=sha(body),prior_scope="ND control only")
    c.bind_prior(ctx,helpers.parent)
    return ctx,arm


expected=private(c.expected,__file__=__file__)
run=private(c.s.run,_run=private(base.run,expected=expected))
inspect=private(c.inspect,expected=expected)
compare=private(c.compare,_compare=private(c._compare,inspect=inspect))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("--helpers",type=Path,required=True)
    cli.add_argument("--owner",type=Path)
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    ctx,arm=setup(opt.helpers.resolve(strict=True))
    if opt.action=="run":
        run(ctx)
        return
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Bobs"),"Bobs",1)
        result=dict(role="Bobs",diagnostic_only=True,free_admission=False,
                    plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                    binding=ctx.binding,launcher=plan["launcher_sha"],formal=False)
    else:
        owner=opt.owner.resolve(strict=True)
        result=compare(ctx,arm,owner)
        receipts=z.receipts(owner/"Bobs",ctx.rendered["tw_observe.py"])
        result.update(pack_receipts=receipts,exact_roundtrips=252,formal=False,
                      same_input_checks_on_packed_service=False,diagnostic_only=True)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.owner and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
