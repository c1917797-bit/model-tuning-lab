"""Trace only the 512 committed rows of request-26 under the original Q32 order.

trace26.py {plan,run,audit} {A,P} --helpers D/pressure02 --workspace W
audit additionally needs --owner OWNER. On A add --parent-owner P for the pair.
Only run starts service, always under a separate MAIN owner. No timing credit.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace as NS

import vanilla26 as v
from vanilla26 import I,KEY,OBS,OWNERS,POSITION,base,check,digest,n,private,review,s,w

HERE=Path(__file__).resolve().parent
PINS={"trace26_probe.py":"fbdd5c4f5a8186c2d9293af97b90fad4f883ca8e4cd32cea91a1a03c147ecf4a",
      "vanilla26.py":"df2ae204d85f51b463713628ada4bcc458d09af07cc7a1702d8e49a5c02b0076",
      "first22_probe.py":s.free.PROBE}


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"source drift "+k)
    first=s.free.first
    check(Path(first.__file__).resolve()==HERE/"first22_probe.py","first22 source")
    source=w.render(prompt)
    body=w.free21.patch(source,w.sha(source),[
        ("        selected26=None\n",
         "        point26=_snapshot26(self,rows,logits,meta) if rank==0 else None\n"
         "        selected26=None\n"),
        ("results=results,witness26=witness26)",
         "results=results,witness26=witness26,trace26=_commit26(point26,results))")])
    start=first.EXTRA.index("def _digest22(")
    end=first.EXTRA.index("def _snapshot22(",start)
    body+=f"\n_RUNNER26={first.RUNNER!r}\n".encode()+first.EXTRA[start:end].encode()
    body+=w.blob(HERE/"trace26_probe.py")
    compile(body,"<tw_observe.trace26>","exec")
    return body


def attach(ctx,arm,observer):
    site=ctx.mp.stage.__globals__["HERE"]
    class Site:
        def __truediv__(self,key):
            if key=="tw_observe.py":
                return NS(read_bytes=lambda:observer)
            return site/key
    ctx.mp=NS(stage=private(ctx.mp.stage,HERE=Site()))
    ctx.arm=arm
    ctx.rendered={**ctx.rendered,"tw_observe.py":w.sha(observer)}
    ctx.binding=dict(ctx.binding,arm=arm,trace_sources=PINS,trace="committed rows only")
    return ctx


def setup(helpers,workspace):
    a,control,p=v.setup(helpers,workspace)
    observer=render(a.prompt)
    return attach(a,"A",observer),control,attach(p,"P",observer)


def expected(ctx,root,role,port):
    original=v.expected if ctx.arm=="A" else w.expected
    return private(original,__file__=__file__)(ctx,root,role,port)


def validate(frame,point,events,ids,start,prompt_last,prompt):
    slot=point["slot"]
    key,offset,q,count=frame["rows"][slot]
    initial=offset<s.Q32
    end=s.Q32+start
    check(point["previous"]==start and point["input_start"]==offset and point["q"]==q
          and key==point["prompt"]==prompt and point["end"]==end
          and point["prefix"]==OBS.token_hash(ids[:start]) and
          point["input_last"]==OBS.token_hash([prompt_last if not start else ids[start-1]])
          and point["draft"]==frame["results"][slot][4] and
          ((initial and start==0 and offset+q==s.Q32 and count==0)
           or (not initial and offset+1==end and q==1+count)),"host input or draft drift")
    rows=point["scores"]
    check(len(rows)==min(frame["results"][slot][0],512-start) and len(rows)>0,
          "committed score count")
    result=[]
    for j,row in enumerate(rows):
        ev=events[start+j]
        expected_role=("prefill" if initial else "direct" if not count else "bonus" if j
                       else "accepted" if frame["results"][slot][1] else "rejected")
        check(ev.step==frame["step"] and ev.slot==slot and ev.role==expected_role and
              ev.start==offset and ev.length==q and ev.draft==(point["draft"] if not j else None)
              and row["flat"]==slot+sum(x[3] for x in frame["rows"][:slot])+j,"event mapping")
        h,l=row["hidden"],row["logits"]
        check(h["width"]==5120 and h["dtype"]=="torch.bfloat16" and
              type(l["width"]) is int and l["width"]>=2 and
              l["dtype"] in ("torch.bfloat16","torch.float32") and
              all(review.valid(t) for t in (h["sha256"],l["sha256"],row["fp32"])) and
              (l["dtype"]!="torch.float32" or l["sha256"]==row["fp32"]),"score ABI")
        witness=frame["witness26"]
        if not j and witness is not None:
            check(witness["raw"]["sha256"]==row["fp32"] and witness["index"]==row["flat"],
                  "witness score drift")
        result.append(dict(position=start+j+1,step=ev.step,slot=slot,offset=ev.offset,
                           role=ev.role,flat=row["flat"],prefix=point["prefix"],draft=point["draft"],
                           hidden=h["sha256"],logits=l["sha256"],dtype=l["dtype"],width=l["width"],
                           choice=OBS.token_hash(ids[start+j:start+j+1])))
    return result


def trace(ctx,owner,arm):
    root=owner/("Aobs" if ctx.arm=="A" else "Bobs")
    rows=[]
    for rank in range(4):
        path=root/"q38_observe"/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"observer trace drift")
        for line in raw.splitlines()[1:]:
            frame=json.loads(line)
            slots=[i for i,(key,start,q,_) in enumerate(frame["rows"])
                   if key==ctx.prompt and start+q>=s.Q32]
            point=frame["trace26"]
            check((point is not None)==(rank==0 and bool(slots)),"trace coverage")
            if point is None:
                continue
            check(slots==[point["slot"]],"prompt row")
            rows.extend(validate(frame,point,arm["events"][I],arm["rows"][I]["ids"],
                                 len(rows),ctx.prompts[I][-1],ctx.prompt))
    check(len(rows)==512 and len({(x["dtype"],x["width"]) for x in rows})==1,"trace ABI")
    return rows,dict(committed=len(rows),role_counts=dict(Counter(x["role"] for x in rows)),
                     input_batch_prefix_verified=True,sampler_drafts_verified=True,
                     summary_sha256=w.sha(json.dumps(rows,sort_keys=True).encode()),
                     first=rows[0],focus=rows[POSITION-1])


def batches(arm):
    outputs=[[] for _ in arm["layout"]]
    drafts=[[] for _ in arm["layout"]]
    for i,(row,events) in enumerate(zip(arm["rows"],arm["events"])):
        for t,ev in zip(row["ids"],events):
            outputs[ev.step-1].append((i,t,ev))
            if ev.role!="bonus":
                drafts[ev.step-1].append((i,ev.draft))
    return outputs,drafts


def compare(x,y,xr,yr):
    # A different output/event at step s disqualifies s+1, not the inputs at s.
    first=w.FC.first_diff
    xout,xd=batches(x)
    yout,yd=batches(y)
    layout=first(x["layout"],y["layout"])
    drafts=first(xd,yd)
    output=first(xout,yout)
    end=min([len(xout),len(yout)]+[i-1 for i in (layout,drafts) if i]+([output] if output else []))
    check(len(xr)==len(yr)==512,"paired coverage")
    eligible=[]
    for a,b in zip(xr,yr):
        if a["step"]>end or any(a[k]!=b[k] for k in (
                "step","position","slot","offset","flat","draft","prefix","dtype","width")):
            break
        eligible.append((a,b))
        if a["choice"]!=b["choice"] or a["role"]!=b["role"]:
            break
    def differences(pairs,key):
        hits=[(a,b) for a,b in pairs if a[key]!=b[key]]
        return dict(count=len(hits),first=hits[0][0]["position"] if hits else None,
                    step=hits[0][0]["step"] if hits else None)
    all_rows=list(zip(xr,yr))
    fields=("hidden","logits","choice")
    return dict(batch_layout_first=layout,batch_draft_first=drafts,batch_output_or_event_first=output,
                matched_through_step=end,comparable_rows=len(eligible),
                prefix={k:differences(eligible,k) for k in fields},
                observed_without_context_gate={k:differences(all_rows,k) for k in fields},
                localization_only=True,causal_attribution=False)


def audit(opt,a,control,p):
    refs=review.historical(opt.helpers)
    inspect_p=private(review.inspect,expected=expected)
    if opt.arm=="P":
        doc,arm=inspect_p(p,control,opt.owner,refs["P"])
        _,doc["trace"]=trace(p,opt.owner,arm)
        return doc
    check(opt.owner.name not in OWNERS.values() and opt.owner!=opt.parent_owner,"new A owner")
    arm=private(n.inspect,expected=expected)(a,opt.owner)
    obs=v.evidence(a,opt.owner,arm)
    align=n.pair(control,arm)
    local=v.context(control,arm,align,obs)
    appearance=arm["first"]==arm["dispatched"]==a.keys[2:]
    check(appearance,"order")
    rows,summary=trace(a,opt.owner,arm)
    strict=align["exact"] and local["eligible"] and obs["raw_max_all"]
    doc=dict(binding=a.binding,A1=control["summary"],A_trace=arm["summary"],A1_trace=align,
             evidence=obs,trace=summary,local_A=local,replay_exact=strict,strict_A=strict,
             first_appearance=appearance,formal=False,numerical_gate_passed=False,free_admission=False,
             formal_performance=False,historical_logits=False,causal_attribution=False)
    if opt.parent_owner:
        parent,other=inspect_p(p,control,opt.parent_owner,refs["P"])
        other_rows,parent["trace"]=trace(p,opt.parent_owner,other)
        loc=v.context(refs["P"],other,parent["reference"],parent["evidence"])
        pair=v.compare(arm,other,obs,parent,local,loc)
        scan=compare(arm,other,rows,other_rows)
        doc.update(parent=parent,local_P=loc,A_P=pair,scan=scan,
                   replay_exact=strict and parent["replay_exact"] and pair["alignment"]["exact"])
    return doc


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action",choices=("plan","run","audit"))
    cli.add_argument("arm",choices=("A","P"))
    for name in ("helpers","workspace","owner","parent-owner"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),
                         required=name in ("helpers","workspace"))
    opt=cli.parse_args()
    check(bool(opt.owner)==(opt.action=="audit") and
          (not opt.parent_owner or opt.owner and opt.arm=="A"),"owner arguments")
    a,control,p=setup(opt.helpers,opt.workspace)
    ctx,role=(a,"Aobs") if opt.arm=="A" else (p,"Bobs")
    if opt.action=="run":
        private(base.run,expected=expected)(ctx,role)
        return
    if opt.action=="plan":
        plan,_=expected(ctx,Path("/plan")/role,role,1)
        result=dict(arm=ctx.arm,role=role,plan_only=True,formal=False,binding=ctx.binding,
                    plugins=plan["plugin_hashes"],env=plan["plugin_env"],launcher=plan["launcher_sha"])
    else:
        result=audit(opt,a,control,p)
        result.update(source=digest(__file__),observation="rank-0 sample_hidden_states and raw logits")
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if opt.action=="audit" and not result["replay_exact"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
