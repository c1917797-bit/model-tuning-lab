"""Q32 ordered native diagnostic following the free C sampler's first appearances.

Usage in tw19wd: q32native27.py {plan,run,audit} --helpers D/pressure02
--candidate FREE_C_OWNER. For audit add --owner NATIVE_OWNER and optionally
--control FREE_A_OWNER. Only MAIN runs the service. No timing credit.
"""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace as NS

import q32free27 as free
from q32free27 import OBS,base,c,s,t,check,digest,private,sha,first,read_sse,I,POS

HERE=Path(__file__).resolve().parent
KEY=OBS.fc.KEYS[I]
PINS={"q32free27.py":"96ae7530729903cf3de0df3ad75788c85f0bf55ffc78e61ba3f9122221e549e7",
      "free26_sse.py":"ffce11f2f8b2ff643a7244ba306e3b5977c2557771a355cae7f5e8ce980e2b06",
      "native25.py":"178940d9987c4c71b6dbe4974d2c57efd60a7d1ae605571662c1383e706cca1b",
      "stack_order22.py":"f0d334670c2b527c51d22635a9c6e4f63240b5a38a72d615768f3e2ffca79621"}
NATIVE=t.n


def reopen(helpers,owner,role):
    ctx=free.setup(helpers,role)
    check(owner.parent==ctx.scope and not (owner/role/"q38_wave").exists(),"not a free arm")
    if role=="Bobs":
        c.bind_prior(ctx,helpers.parent)
    data=free.inspect(ctx,owner,role)
    return ctx,data


def configure(ctx,layout,source,pins):
    """Only the 34 prompt hashes in their first-observed order enter the API window."""
    keys=s.nat.sequence(layout,map(s.nat.tw_wave.content,ctx.prompts))
    window=s.nat.render(keys)
    check(ctx.arm=="A" and ctx.length==s.Q32 and len(keys)==34 and KEY=="request-20"
          and set(ctx.rendered)=={"tw_capture.py","tw_observe.py"} and
          all(pins[k]==h for k,h in ctx.rendered.items()),"observer or scope drift")
    original=ctx.mp.stage.__globals__["HERE"]

    class Site:
        def __truediv__(self,key):
            if key=="tw_wave.py":
                return NS(read_bytes=lambda:window)
            check(key in ("tw_capture.py","tw_observe.py"),"unexpected candidate source")
            return original/key

    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.rendered={**ctx.rendered,"tw_wave.py":sha(window)}
    ctx.keys=keys
    ctx.binding=dict(source=source["owner"],source_plan=source["plan_sha256"],
                     source_traces=source["trace_sha256"],layout=source["layout_sha256"],
                     replay_role="Aobs",window=sha(window),order_sha256=sha("".join(keys).encode()),
                     order_origin="first worker appearance in free C, not a measured API enqueue",
                     observer=ctx.rendered["tw_observe.py"],target=KEY,diagnostic_sources=PINS)
    return ctx


def setup(helpers,candidate):
    for k,h in {**s.PINS,**PINS}.items():
        check(digest(HERE/k)==h,"source drift "+k)
    source,data=reopen(helpers,candidate,"Bobs")
    _,arm,_=data
    ctx=free.setup(helpers,"Aobs")
    check(ctx.prompt==source.prompt and ctx.prompts==source.prompts and
          base.q64.sha_env(ctx.env)==ctx.env_sha==source.env_sha,"frozen inputs or environment")
    return configure(ctx,arm["layout"],arm["summary"],source.rendered),data


expected=private(NATIVE.expected,__file__=__file__)
inspect=private(NATIVE.inspect,expected=expected)


def historical(scope,payload):
    refs={}
    pins={}
    for key,folder in free.REFS.items():
        path=scope/folder/"client"/KEY
        req,seq=read_sse(path,s.Q32)
        check(req==payload,"historical payload")
        refs[key]=seq
        pins[key]={k:digest(path/k) for k in ("receipt.json","request.json","response.sse")}
    check(refs["A"]==refs["A2"]==refs["P"] and refs["V"]==refs["M"] and
          first(refs["A"],refs["V"])==POS,"historical A1/A2/P vs V/M")
    return refs,pins


def relation(refs,ids):
    prefix=ids[:POS-1]==refs["A"][:POS-1]
    matches=[name for name,seq in refs.items() if seq[POS-1]==ids[POS-1]]
    branch=("different_prefix" if not prefix else "A1" if "A" in matches else
            "V_M" if "V" in matches else "other")
    return dict(first_difference={k:first(v,ids) for k,v in refs.items()},same_prior_ids=prefix,
                output_280=branch,selected_sha256=OBS.token_hash(ids[POS-1:POS]))


def comparison(x,y,xr,yr):
    align=s.nat.align(x,y)
    scan=t.compare(x,y,xr,yr)
    http=align["http"]
    current=first(x["rows"][I]["ids"],y["rows"][I]["ids"])
    check(len(xr)==len(yr)==512 and len(x["rows"])==len(y["rows"])==34,"arm coverage")
    for arm,records in ((x,xr),(y,yr)):
        check(all(r["position"]==j+1 and r["choice"]==OBS.token_hash([v]) for j,(r,v) in
                  enumerate(zip(records,arm["rows"][I]["ids"]))),"record vs HTTP")
    fields=("prefix","draft","hidden","logits","dtype","width","top","choice","role","flat")
    first_fields={k:next((j+1 for j,(l,r) in enumerate(zip(xr,yr)) if l[k]!=r[k]),None)
                  for k in fields}
    def at(j):
        a,b=xr[j-1],yr[j-1]
        left,right=x["events"][I][j-1],y["events"][I][j-1]
        return dict(position=j,within_comparable_prefix=j<=scan["comparable_rows"],
                    same_prior_ids=x["rows"][I]["ids"][:j-1]==y["rows"][I]["ids"][:j-1],
                    events=[left._asdict(),right._asdict()],observations=[a,b])
    gates=dict(complete_http=http["warm_exact"]==2 and http["measured_exact"]==32,
               full_layout=align["same_layout"],
               all_events=all(v==n for k,n in (("warm_matches",1024),("measured_matches",16384))
                              for v in align[k].values()),
               all_target_rows=scan["comparable_rows"]==512 and all(v is None for v in first_fields.values()))
    return dict(alignment=align,scan=scan,first_fields=first_fields,first_id=current,
                at_280=at(POS),at_current_split=at(current) if current else None,gates=gates)


def audit(helpers,ctx,data,owner,control=None):
    report,candidate,cr=data
    check(owner.name!=ctx.binding["source"] and owner.parent==ctx.scope,"owner reuse")
    arm=inspect(ctx,owner)
    rows,summary=free.read_trace(ctx,owner,arm)
    payload,ids=read_sse(owner/"Aobs"/"client"/KEY,s.Q32)
    check(ids==arm["rows"][I]["ids"],"independent native SSE")
    refs,pins=historical(ctx.scope,payload)
    compared=comparison(arm,candidate,rows,cr)
    gates=dict(compared["gates"],admission=arm["first"]==arm["dispatched"]==ctx.keys[2:],
               coverage=report["coverage"]["prior_complete"])
    branch={"ordered_A":relation(refs,ids),"free_C":relation(refs,candidate["rows"][I]["ids"])}
    result=dict(binding=ctx.binding,Aobs=dict(service=arm["summary"],trace=summary),
                Bobs=report,ordered_A_vs_free_C=compared,gates=gates,replay_exact=all(gates.values()),
                history=dict(pins=pins,A_is_A1=True,old_split=POS,relations=branch),target=KEY,
                diagnostic_only=True,ordered_api_only=True,free_pair=False,formal=False,
                formal_performance=False,numerical_gate_passed=False,causal_attribution=False,
                limitations=["Only request-20 has hidden, raw logits and host input prefix digests.",
                             "No processor scores. A raw non-top1 can include masks or ties.",
                             "Historical services provide SSE output comparisons only."])
    if control:
        check(control.parent==ctx.scope and control.name not in (owner.name,ctx.binding["source"]),
              "control reuse")
        ctrl,(detail,other,old_rows)=reopen(helpers,control,"Aobs")
        check(ctrl.rendered=={k:v for k,v in ctx.rendered.items() if k!="tw_wave.py"} and
              ctrl.env_sha==ctx.env_sha,"free control site")
        branch["free_A"]=relation(refs,other["rows"][I]["ids"])
        result.update(free_A=detail,free_A_vs_ordered_A=comparison(other,arm,old_rows,rows),
                      free_A_vs_free_C=comparison(other,candidate,old_rows,cr))
    result["shared_280_alternative"]=all(branch[k]["output_280"]=="V_M" for k in ("ordered_A","free_C"))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("plan","run","audit"))
    for name in ("helpers","candidate","control","owner"):
        parser.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),
                            required=name in ("helpers","candidate"))
    args=parser.parse_args()
    check(bool(args.owner)==(args.action=="audit") and (not args.control or args.owner),
          "only audit takes --owner [--control]")
    ctx,data=setup(args.helpers,args.candidate)
    if args.action=="run":
        private(base.run,expected=expected)(ctx,"Aobs")
        return
    if args.action=="plan":
        plan,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        result=dict(role="Aobs",binding=ctx.binding,plugins=plan["plugin_hashes"],
                    env=plan["plugin_env"],launcher=plan["launcher_sha"],simultaneous=True,
                    diagnostic_only=True,formal=False,prior_complete=data[0]["coverage"]["prior_complete"])
    else:
        result=audit(args.helpers,ctx,data,args.owner,args.control)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if args.action=="audit" and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
