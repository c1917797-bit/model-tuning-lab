"""Replay a free Q64 probe23 Bobs admission order with a native Aobs worker.

Run next to probe23.py after MAIN admission. The API window sees only the
first-appearance order of 34 prompt hashes. No generated tokens, MTP choices,
logits, placement or scheduler plan go into the replay. Audit both owners
from their raw traces on the same host. Never count this as a free pair.

replay23.py {plan,run,audit} --helpers D/pressure02 --frozen FILE --source B_OWNER
Only audit takes --owner A_REPLAY_OWNER.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace as NS

import natural22 as nat
import probe23 as p
from probe23 import base, check, depth, digest, free, private, sha

HERE=Path(__file__).resolve().parent
PROBE="0e56fd106358106348c2d27ba6daaf2d671ed38dc06d5a339001484b7a32edfd"
KEYS=free.obs.fc.KEYS
ANCHORS=p.fx.ANCHORS23


def prepare(ctx,source):
    """Reopen the original B using its own launcher and deployment before staging A."""
    check(Path(p.__file__).resolve()==HERE/"probe23.py" and digest(p.__file__)==PROBE
          and p.stack.nat is nat and ctx.length==65536,"free probe or replay scope")
    candidate=p.inspect(ctx,source,"Bobs")
    b=candidate[0]
    keys=nat.sequence(b["layout"],map(nat.tw_wave.content,ctx.prompts))
    window=nat.render(keys)
    observer=p.render(p.blob(HERE/"tw_observe.py"))
    bodies={"tw_wave.py":window,"tw_observe.py":observer}

    class Site:
        def __truediv__(self,key):
            if key in bodies:
                return NS(read_bytes=lambda:bodies[key])
            check(key=="tw_capture.py","non-native module")
            return HERE/key

    # Only the launcher plan binds the original receipts. Neither the model
    # nor the API needs the B directory, projection hashes or sampled results.
    summary=b["summary"]
    binding=dict(free_role="Bobs",replay_role="Aobs",source=source.name,
                 source_plan=summary["plan_sha256"],layout=summary["layout_sha256"],
                 source_summary=sha(json.dumps(summary,sort_keys=True,allow_nan=False).encode()),
                 window=sha(window),order_sha256=sha("".join(keys).encode()))
    native=NS(**vars(ctx))
    native.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    native.binding,native.keys=binding,keys
    return native,candidate


def expected(ctx,root,role,port):
    check(role=="Aobs" and ctx.length==65536,"native Q64 only")
    pins={"tw_wave.py":ctx.binding["window"],"tw_capture.py":p.stack.SITE["tw_capture.py"],
          "tw_observe.py":p.OBSERVER}
    get=private(base.expected,spec=nat.spec,SOURCES=pins,__file__=__file__)
    plan,files=get(ctx,root,role,port)
    env=plan["plugin_env"]
    check(env["VLLM_PLUGINS"]==ctx.h.BASE+",q38_observe,q38_wave" and
          env["Q38_OBSERVE_LENGTH"]=="65536" and env["Q38_WAVE"]==str(root/"q38_wave")
          and not any(k.startswith("Q38_WEAVE") for k in env)
          and plan["plugin_hashes"]==pins and plan["simultaneous"] is True,"native plugin scope")
    plan.update(first_probe=free.PROBE,projection_probe=p.EXTENSION,free_admission=False,
                natural_replay=ctx.binding,ordered_api_only=True)
    return plan,files


run=private(base.run,expected=expected)


def inspect(ctx,owner):
    check(owner.name!=ctx.binding["source"],"independent replay owner required")
    entry=NS(q64=base.q64,expected=expected)
    raw=private(free.obs.arm,entry=entry)
    ordered=private(nat.ordered.audit,read_arm=raw,validate=nat.validation(ctx.keys))
    a=private(depth.audit,entry=entry,bind_arm=lambda ctx:ordered)(ctx,owner,"Aobs")
    root=owner/"Aobs"
    x=p.first_audit(root,a)
    info,records=p.projection(root,a,x)
    a["summary"].update(projection=info,first_trace_sha256=x["trace_sha256"])
    return a,x,records


def all_rows(left,right):
    """Report each of 34 x 12 logical samples, never the digests of model values."""
    check(set(left)==set(right)=={(key,pos) for key in KEYS for pos in ANCHORS},
          "incomplete logical anchor grid")
    counts,by_path,rows=Counter(),{},{}
    placement=("step","slot","row","start","q","total")
    for key in KEYS:
        # Order is ANCHORS. Empty rank lists mean all four ranks agree.
        rows[key]=current=dict(input_diff_ranks=[],before_diff_ranks=[],same_after=[],
                               same_placement=[],candidate_split=[])
        for pos in ANCHORS:
            a,b=left[key,pos],right[key,pos]
            def different(field):
                check(len(a[field])==len(b[field])==4,"projection TP coverage")
                return [i for i in range(4) if a[field][i]!=b[field][i]]
            inputs=different("inputs")
            local=different("local_sums")
            after=a["reduced"]==b["reduced"]
            matched=all(a["loc"][k]==b["loc"][k] for k in placement)
            split=b["loc"]["split"]
            current["input_diff_ranks"].append(inputs)
            current["before_diff_ranks"].append(local)
            current["same_after"].append(after)
            current["same_placement"].append(matched)
            current["candidate_split"].append(split)
            cohort="warm" if key.startswith("warmup") else "measured"
            name=cohort+("_split" if split else "_native")
            values=dict(total=1,same_input=not inputs,same_before=not local,same_after=after,
                        same_placement=matched,changed_after_same_local=not local and not after)
            counts.update(values)
            by_path.setdefault(name,Counter()).update(values)
    return dict(positions_zero_based=list(ANCHORS),ranks_zero_based=True,sparse_anchors_only=True,
                totals=counts,by_candidate_path=by_path,requests=rows)


def compare(ctx,source,owner):
    native=inspect(ctx,owner)
    a,x,u=native
    b,y,v=source
    result=p.compare(native,source)
    alignment=nat.align(a,b)
    check(result.pop("full")==alignment["http"],"HTTP comparison drift")
    result.update(Aobs=a["summary"],Bobs=b["summary"],alignment=alignment,
                  uncovered_rows=b["summary"]["uncovered_rows"],vtc22=b["summary"]["vtc22"])
    matches=all_rows(u,v)
    totals=matches["totals"]
    gates=nat.gates(result)
    gates.update(first_appearance=a["first"]==a["dispatched"]==ctx.keys[2:],
                 gdn_coverage=result["vtc22"]["unverified_shape_layer_count"]==0,
                 warm_first_hidden=all(x["records"][k]["hidden"]==y["records"][k]["hidden"]
                                       for k in KEYS[:2]),
                 warm_first_logits=all(x["records"][k]["logits"]==y["records"][k]["logits"]
                                       for k in KEYS[:2]))
    for field in ("same_input","same_before","same_after","same_placement"):
        gates["projection_"+field]=totals[field]==totals["total"]
    result.update(gates=gates,replay_exact=all(gates.values()),logical_rows=matches)
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    for name in ("helpers","frozen","source","owner"):
        parser.add_argument("--"+name,type=Path,required=name!="owner")
    opt=parser.parse_args()
    check(bool(opt.owner)==(opt.action=="audit"),"only audit requires --owner")
    base_ctx=p.setup(opt.helpers.resolve(strict=True),opt.frozen.resolve(strict=True))
    ctx,b=prepare(base_ctx,opt.source.resolve(strict=True))
    if opt.action=="run":
        run(ctx,"Aobs")
        return
    report=dict(binding=ctx.binding,length=65536,prior=ctx.prior,role_order=["Aobs","Bobs"],
                free_pair=False,ordered_api_only=True,formal=False,formal_performance=False,
                causal_attribution=False,numerical_gate_passed=False)
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        check(base.q64.sha_env(ctx.env)==ctx.env_sha,"base environment")
        summary=b[0]["summary"]
        report.update(plan_only=True,plugins=plan["plugin_hashes"],env=plan["plugin_env"],
                      launcher=plan["launcher_sha"],uncovered_rows=summary["uncovered_rows"],
                      vtc22=summary["vtc22"])
    else:
        report.update(compare(ctx,b,opt.owner.resolve(strict=True)))
    print(json.dumps(report,sort_keys=True,allow_nan=False))
    if not report.get("replay_exact",True):
        raise SystemExit(2)


if __name__=="__main__":
    main()
