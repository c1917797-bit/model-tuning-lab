"""Q64 native admission replay for a free q64free27 Bobs owner. Diagnostic only.

In tw19wd: plan/run/audit --helpers D/pressure02 --frozen FILE --coverage-pin SHA
--candidate C_OWNER. Only audit takes --owner REPLAY_OWNER and optionally
--control FREE_NATIVE_OWNER. Only run starts a native service, under MAIN.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import q64free27 as z
import replay23 as legacy
from q64free27 import HERE,base,check,digest,p,private,sha

SOURCES={"q64free27.py":"7e8b6790f95990ba9e3eca601645be00fc6814089b5caee058664110e04a541e",
         "replay23.py":"96c7f1d2470f083e2e9847d36579a94acba991b2206b6f3ab4aebca7dcf35a0b"}


def prepare(ctx,source,receipts):
    for mod in (z,legacy):
        path=HERE/(mod.__name__+".py")
        check(Path(mod.__file__).resolve()==path and digest(path)==SOURCES[path.name],
              "replay source "+path.name)
    observed=z.inspect(ctx,source,"Bobs",receipts)
    # Reuse the sealed first-appearance window. The only steering input is
    # the ordered list of prompt digests recovered from actual worker rows.
    proxy=NS(__file__=p.__file__,stack=p.stack,blob=p.blob,
             render=lambda src:z.render(src,ctx.prompt),inspect=lambda *args:observed[0])
    native,_=private(legacy.prepare,p=proxy)(ctx,source)
    keys=[z.OBS.token_hash(prompt) for prompt in ctx.prompts]
    order=observed[0][0]["summary"]["first_seen_worker"]
    check(native.keys==keys[:2]+[keys[z.OBS.fc.KEYS.index(k)] for k in order],
          "worker order reconstruction")
    native.binding.update(observer=ctx.rendered["tw_observe.py"],sources=SOURCES,
                          focus=z.KEY,limit=z.LIMIT)
    return native,observed


def expected(ctx,root,role,port):
    proxy=NS(stack=z.STACK,OBSERVER=ctx.binding["observer"],EXTENSION=p.EXTENSION)
    return private(legacy.expected,p=proxy,__file__=__file__)(ctx,root,role,port)


def covered(candidate):
    summary=candidate[0][0]["summary"]
    direct=summary["vtc22"]
    return bool(not summary["uncovered_rows"] and direct["unverified_shape_layer_count"]==0
                and direct["direct_calls"]>0 and direct["verified_calls"]==0
                and direct["direct_calls"]+4*sum(direct["fallback_per_rank"].values())
                    ==direct["steps"]*48*4)


def inspect(ctx,owner):
    proxy=NS(first_audit=private(p.free.first.audit,render=lambda src:z.render(src,ctx.prompt)),
             projection=private(p.projection,OBSERVER=ctx.binding["observer"]))
    native=private(legacy.inspect,p=proxy,expected=expected)(ctx,owner)
    a,init,_=native
    rows=z.trace(ctx,owner/"Aobs",a,init["records"][z.KEY])
    a["summary"]["focus"]=dict(key=z.KEY,positions=len(rows),at_27=z.public(rows[z.POSITION-1]),
            digest=sha(json.dumps(rows,sort_keys=True,allow_nan=False).encode()))
    return native,rows


def compare(ctx,source,native):
    out=private(legacy.compare,inspect=lambda *_:native[0])(ctx,source[0],None)
    scan=z.scan(native,source)
    # Compare every sampled position, including target/bonus role and real draft.
    # Equal emitted IDs alone cannot pass this diagnostic.
    left,right=native[1],source[1]
    check(all([x["position"] for x in seq]==list(range(1,z.LIMIT+1)) for seq in (left,right)),
          "focus positions")
    same={k:sum(a[k]==b[k] for a,b in zip(left,right))
          for k in ("hidden","logits","draft","accepted","role","choice","step","slot","offset")}
    out["gates"].update(covered_C=covered(source),focus_hidden=same["hidden"]==z.LIMIT,
                        focus_logits=same["logits"]==z.LIMIT,focus_all_rows=left==right)
    out.update(focus_scan=scan,focus_agreements=same,replay_exact=all(out["gates"].values()))
    return out


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    for name in ("helpers","frozen","candidate","owner","control"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),
                         required=name in ("helpers","frozen","candidate"))
    cli.add_argument("--coverage-pin",required=True)
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit") and (not opt.control or
          opt.action=="audit" and opt.control not in (opt.owner,opt.candidate)),"owner identity")
    ctx,receipts=z.setup(opt.helpers,opt.frozen,opt.coverage_pin)
    native,source=prepare(ctx,opt.candidate,receipts)
    ready=covered(source)
    if opt.action=="run":
        check(ready,"incomplete C coverage")
        private(base.run,expected=expected)(native,"Aobs")
        return
    report=dict(binding=native.binding,prior=native.prior,ready=ready,free_pair=False,
                ordered_api_only=True,numerical_gate_passed=False,formal=False,
                formal_performance=False,causal_attribution=False)
    if opt.action=="plan":
        plan,_=expected(native,Path("/plan/Aobs"),"Aobs",1)
        check(base.q64.sha_env(native.env)==native.env_sha,"base environment")
        summary=source[0][0]["summary"]
        report.update(plan_only=True,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                      launcher=plan["launcher_sha"],uncovered_rows=summary["uncovered_rows"],
                      vtc22=summary["vtc22"])
    else:
        replay=inspect(native,opt.owner)
        report.update(compare(native,source,replay))
        for role,arm in (("Aobs",replay),("Bobs",source)):
            report[role]["historical"]=z.historical(ctx,arm[0][0])
        if opt.control:
            free=z.inspect(ctx,opt.control,"Aobs",receipts)
            report["free_reference"]=dict(owner=opt.control.name,
                  historical=z.historical(ctx,free[0][0]),versus_C=z.scan(free,source),
                  versus_native_replay=z.scan(free,replay))
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if not ready or not report.get("replay_exact",True):
        raise SystemExit(2)


if __name__=="__main__":
    main()
