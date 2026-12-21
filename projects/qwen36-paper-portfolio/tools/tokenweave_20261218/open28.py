"""Free packed Q32 combination and independent native alignment.
Only the controlled R arm reads candidate input-order digests. Both free
arms retain their original HTTP results; never count a replay as free.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import q32native27 as n
import pack_live28 as z
from q32native27 import free as f,base,c,s,t,check,digest,private,sha

HERE=Path(__file__).resolve().parent
PINS={"pack28.py":z.PINS["pack28.py"],
      "pack_live28.py":"536c75280deb86c615457e4b8dcc8b7a270b330c97415a6ff7aa177aa7f9618c",
      "q32native27.py":"d057a68b9c16357187b97ca940529c9289d08078e6446f52f122282223d2a482",
      **n.PINS}


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"source drift "+k)
    body=f.render(prompt)
    pack=c.blob(HERE/"pack28.py")
    ext=b"\n\ndef _pack_assert28(ok,why):\n    if not ok:\n        raise RuntimeError(why)\n"
    body+=ext+f"\n_PACK28_SHA={sha(pack)!r}\n_PACK28_SRC={pack!r}\n".encode()+z.LIVE.replace(
        "_check21","_pack_assert28").encode()
    compile(body,"<tw_observe.open28>","exec")
    return body


def setup(helpers):
    ctx=private(f.setup,render=render)(helpers,"Bobs")
    check(ctx.rendered["tw_observe.py"]==sha(render(ctx.prompt)) and
          all(ctx.rendered[k]==h for k,h in c.SITE.items()),"runtime binding")
    c.bind_prior(ctx,helpers.parent)
    return ctx


def expected(ctx,root,role,port):
    check(role=="Bobs","packed observer only")
    plan,files=private(f.expected,__file__=__file__)(ctx,root,role,port)
    plan.update(load28=PINS,variant="C plus GateUp NZ",prior_scope="ND control only")
    return plan,files


def inspect(ctx,owner,role):
    if role=="Aobs":
        check(ctx.rendered["tw_observe.py"]==sha(f.render(ctx.prompt)),"unmodified A")
        return f.inspect(ctx,owner,role)
    detail,arm,rows=private(f.inspect,expected=expected)(ctx,owner,role)
    proof=z.receipts(owner/role,ctx.rendered["tw_observe.py"])
    detail.update(pack_receipts=proof,exact_roundtrips=252,prior_scope="ND control only")
    return detail,arm,rows


def replay(helpers,candidate):
    src=setup(helpers)
    check(candidate.parent==src.scope and not (candidate/"Bobs"/"q38_wave").exists(),"not free")
    data=inspect(src,candidate,"Bobs")
    report,arm,rows=data
    ctx=f.setup(helpers,"Aobs")
    check(ctx.env_sha==src.env_sha==base.q64.sha_env(ctx.env) and
          ctx.prompt==src.prompt and ctx.prompts==src.prompts,"frozen inputs")
    obs=f.render(ctx.prompt)
    check(ctx.rendered=={"tw_observe.py":sha(obs),"tw_capture.py":src.rendered["tw_capture.py"]}
          and render(src.prompt).startswith(obs+b"\n"),"shared sampler or capture changed")
    # Bind the original observer, not the packed extension, to the native
    # arm. Its code inventory never contains the NZ installation callback.
    ctx=n.configure(ctx,arm["layout"],arm["summary"],dict(ctx.rendered))
    ctx.binding.update(packed_observer=src.rendered["tw_observe.py"],packed_sources=PINS,
                       variant="native R for free NZ",prior_scope="ND control only")
    return ctx,data


native_expected=private(n.NATIVE.expected,__file__=__file__)
native_inspect=private(n.NATIVE.inspect,expected=native_expected)


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("side",choices=("F","R"))
    for name in ("helpers","owner","candidate","control"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),required=name=="helpers")
    opt=cli.parse_args()
    control=opt.control
    check(bool(opt.owner)==(opt.action=="audit")==bool(control)
          and bool(opt.candidate)==(opt.side=="R"),"audit binding")
    if control:
        check(control.name=="tw27-na32.twKm5Pps","wrong free native")
        z.q.sealed(control)
    if opt.side=="R":
        ctx,data=replay(opt.helpers,opt.candidate)
        bind=native_expected
        role="Aobs"
    else:
        ctx=setup(opt.helpers)
        bind=expected
        role="Bobs"
    if opt.action=="run":
        private(base.run,expected=bind)(ctx,role)
        return
    if opt.action=="plan":
        plan,_=bind(ctx,Path("/plan")/role,role,1)
        result=dict(role=role,side=opt.side,plugins=plan["plugin_hashes"],
                    env=plan["plugin_env"],launcher=plan["launcher_sha"],simultaneous=True,
                    diagnostic_only=True,free_admission=opt.side=="F",formal=False)
    elif opt.side=="R":
        result=private(n.audit,inspect=native_inspect)(opt.helpers,ctx,data,opt.owner,control)
    else:
        result=private(f.audit,inspect=inspect)(opt.helpers,ctx,role,opt.owner,control)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.owner and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
