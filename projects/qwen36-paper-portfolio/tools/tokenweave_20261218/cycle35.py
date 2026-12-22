"""Free Q64 candidate only, four-layer cycle trace over eight real mixed steps.

Re-read the original A via its own launcher. No input-order steering, decoded
answer injection, second forward, throughput measurement or formal credit.
"""
import argparse
from hashlib import sha256
from inspect import getsource
import json
from pathlib import Path
from statistics import mean
from types import SimpleNamespace as NS

import q64free27 as z
import cycle32 as cycle
import overlap29 as base
from q64free27 import check,private,p,digest

HERE=Path(__file__).resolve().parent
LIMIT=48
STEPS=(8,40,72,104,136,168,200,232)
COVERAGE="e1062a0b4622f2c11cd988fa8cabb896856dda9516f854d35be4551eb48bf42e"
CTRL="tw27-a64.dBUWCdn5"
MANIFEST="049e29eeacf0b61a457196a563b724137683acf1dca3e63975d4a80ead34a210"
PINS={"q64free27.py":"7e8b6790f95990ba9e3eca601645be00fc6814089b5caee058664110e04a541e",
      "cycle32.py":"7171ce66de2e37a1303f50676ef51564be490fd6f176144ecbf54510452095ef",
      "overlap29.py":"56823471dae421e235adfb3adf9c84a48084d693e0c8bc8b8044ecea486ebc50"}
CORE="edaae217daf4f2200a3e02653603c16b3034d642415daeab34ab099aa2df2e2a"
VTC="6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c"
LIVE="5dfcdb20b1c5b12059065e00164cdc54da4adbbf50dca51bdfba38afdcade366"


def verify():
    for m in (z,cycle,base):
        name=m.__name__+".py"
        f=Path(m.__file__).resolve()
        check(f==HERE/name and sha256(f.read_bytes().replace(b"\r\n",b"\n")).hexdigest()==PINS[name],
              "module changed "+name)
    check(base._CORE29==CORE and z.LENGTH==65536 and z.LIMIT==LIMIT,"observer ABI")
    cycle.pin()


def once(src,a,b):
    check(src.count(a)==1,"anchor "+str(a))
    return src.replace(a,b)


def render(source,prompt):
    verify()
    obs=z.render(source,prompt)
    suffix=cycle.render(obs)[len(obs):]
    suffix=once(suffix,b"start<32768",b"start<65536")
    suffix=once(suffix,b'=="32768"',b'=="65536"')
    suffix=once(suffix,b"(8,24,40,56)",str(STEPS).encode())
    check(b"32768" not in suffix,"unexpected Q32 binding")
    body=obs+suffix
    compile(body,"<tw_observe.cycle35>","exec")
    return body


def adapted(fn,edits,**overrides):
    # Only the three hash-pinned local modules may supply the clock reader.
    verify()
    check(fn in (base.extract,base._eligible29,cycle.summarize),"reader scope")
    text=getsource(fn)
    for old,new in edits:
        text=once(text,old,new)
    namespace=dict(fn.__globals__,**overrides)
    exec(compile(text,"<cycle35.reader>","exec"),namespace)
    return namespace[fn.__name__]


def readers():
    eligible=adapted(base._eligible29,[("start<32768","start<65536")])
    reader=adapted(base.extract,[("ctx.length==32768","ctx.length==65536"),
                                ("len(rows)==512","len(rows)==48")],
                   _STEPS29=STEPS,_eligible29=eligible)
    # A guarded fallback may omit Merge.place. Preserve that as absent, never
    # fabricate a zero-duration event. GDN includes either path. No approval
    # from VTC clocks; the parent verifier independently counts actual hits.
    clock=adapted(cycle.summarize,[
        ('*span(p+"vtc")','*(span(p+"vtc") if p+"vtc.start" in e else ())'),
        ('out[p+tag] = duration(p+tag)',
         'if tag=="vtc" and p+"vtc.start" not in e:\n'
         '                    need(p+"vtc.end" not in e,"partial VTC clock")\n'
         '                    continue\n'
         '                out[p+tag] = duration(p+tag)'),
        ('out[tag] = sum(out[f"{i}/{tag}"] for i in (3,4,5))',
         'if tag=="vtc":\n'
         '            out["vtc_marked_layers"]=sum(f"{i}/vtc" in out for i in (3,4,5))\n'
         '            if out["vtc_marked_layers"]<3:\n'
         '                continue\n'
         '        out[tag] = sum(out[f"{i}/{tag}"] for i in (3,4,5))')])
    collect=private(cycle.extract,base=NS(extract=reader),_STEPS=STEPS,summarize=clock)
    return eligible,clock,collect


def prepare(h):
    verify()
    f=h.parent/"natural-q64.QArrOr70/private/frozen.json"
    ctrl=h.parent.parent/CTRL
    check(h==HERE.parent/"pressure02" and digest(ctrl/"SHA256SUMS")==MANIFEST,"Q64 site")
    ctx,receipts=private(z.setup,render=render)(h,f,COVERAGE)
    check(ctx.rendered["tw_lean.py"]==CORE and ctx.rendered["vtc22.py"]==VTC
          and ctx.rendered["tw_live.py"]==LIVE,"Q64 service drift")
    return ctx,receipts,ctrl,f


expected=private(z.expected,__file__=__file__)
run=private(z.base.run,expected=expected)


def audit(h,ctx,receipts,owner,ctrl,f):
    check(owner.parent==ctrl.parent and ctrl!=owner,"independent service")
    live=private(z.inspect,render=render,expected=expected)(ctx,owner,"Bobs",receipts)
    arm=live[0][0]
    _,_,extract=readers()
    probe=extract(ctx,owner,arm,live[1])
    summary=arm["summary"]
    baseline,proof=z.setup(h,f,COVERAGE)
    check(ctx.prompts==baseline.prompts and ctx.env_sha==baseline.env_sha,"comparison input")
    ref=z.inspect(baseline,ctrl,"Aobs",proof)
    comparison=p.compare(ref[0],live[0])
    focus=z.scan(ref,live)
    details=[sample["slow_rank_ms"] for sample in probe["samples"]]
    keys=probe["partition"]+["whole","attention_cycle","ar_norm_sum","compute_ar_norm_intersection","fia","fla"]
    means={k:mean(x[k] for x in details) for k in keys}
    check(abs(sum(means[k] for k in probe["partition"])-means["whole"])<.005,"clock partition")
    coverage=not summary["uncovered_rows"] and not summary["vtc22"]["unverified_shape_layer_count"]
    full=comparison["full"]
    exact=full["measured_exact"]==32 and full["warm_exact"]==2
    return dict(control=ctrl.name,owner=owner.name,free_admission=True,sampled=STEPS,
                coverage=coverage,free_ids_exact=exact,served=summary,
                history=z.historical(ctx,arm),comparison=comparison,focus=focus,
                probe=probe,means=means,formal=False,numerical_gate_passed=False,
                state_coverage="first emission, request-13 first 48 positions, layer 0 sparse projections",
                timing_gain_claim=False,diagnostic_only=True)


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("side",choices=("Bobs",))
    cli.add_argument("--helpers",type=Path,required=True)
    cli.add_argument("--owner",type=Path)
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"audit owner")
    h=opt.helpers.resolve(strict=True)
    ctx,receipts,ctrl,f=prepare(h)
    if opt.action=="run":
        run(ctx,opt.side)
        return
    if opt.action=="plan":
        readers()
        plan,_=expected(ctx,Path("/plan/Bobs"),opt.side,1)
        out=dict(observer=ctx.rendered["tw_observe.py"],launcher=plan["launcher_sha"],
                 pins=PINS,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                 steps=STEPS,length=65536,prior=ctx.prior,control=CTRL,manifest=MANIFEST,
                 simultaneous=True,free_admission=True,formal=False)
    else:
        out=audit(h,ctx,receipts,opt.owner.resolve(strict=True),ctrl,f)
    print(json.dumps(out,sort_keys=True,allow_nan=False))
    if opt.owner and not (out["free_ids_exact"] and out["coverage"]):
        raise SystemExit(2)


if __name__=="__main__":
    main()
