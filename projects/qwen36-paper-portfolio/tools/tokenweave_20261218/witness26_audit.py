"""Audit deployed witness26 observers against independently reopened ordered services."""
import json
import math
import re
from witness26 import (FC,HERE,KEY,OBS,OWNERS,POSITION,REPORTS,STEP,STEPS,
                       blob,check,digest,expected,n,old,private,s,setup,sha)

I=FC.KEYS.index(KEY)


def valid(token):
    return isinstance(token,str) and re.fullmatch("[0-9a-f]{64}",token) is not None


def top(scores,choice):
    one,x=scores["first"]
    two,y=scores["second"]
    pick,z=scores["choice"]
    count=scores["ties"]
    check(all(valid(t) for t in (one,two,pick,scores["sha256"])) and one!=two and
          pick==choice and type(count) is int and count>=1 and
          all(type(v) in (float,int) and math.isfinite(v) for v in (x,y,z,scores["gap"])) and
          x>=y and x>=z and x-y==scores["gap"] and (count>1)==(x==y)
          and (z==x if pick==one else z==y if pick==two else z<=y)
          and (pick in (one,two) or z!=x or count>2),"top2 or chosen score")
    return z==x


def frame(record,event,pos,choice,stops):
    field=record["witness26"]
    slot=event.slot
    counts=[r[3] for r in record["rows"]]
    selected=record["results"][slot]
    targets,bonus=[],[]
    for d in counts:
        off=len(targets)+len(bonus)
        if d:
            targets.append(off)
        bonus.append(off+d)
    target=sum(counts[:slot]) if counts[slot] else None
    check(record["step"]==event.step and selected[2]==choice and selected[4]==event.draft
          and selected[1]==event.accepted and field["slot"]==slot and
          field["targets"]==targets and field["bonus"]==bonus and field["target"]==target and
          field["index"]==(targets[target] if target is not None else bonus[slot]),
          "sampled slot or raw index")
    raw=field["raw"]
    raw_won=top(raw,choice)
    mask=field["mask"]
    post_won=prior_ok=masked=eos=None
    if target is None:
        check(mask is None and field["calls"]==0 and event.role=="direct","not a direct sample")
    else:
        check(event.role in ("accepted","rejected") and field["calls"]==1 and
              raw==mask["before"] and mask["minimum"]==512 and
              type(mask["prior"]) is int and 0<=mask["prior"]<=512,"mask binding")
        changes=mask["changes"]
        policy=mask["stops"]
        check(policy and len(set(policy))==len(policy) and all(valid(i) for i in policy)
              and changes==(policy if mask["prior"]<512 else []),"actual processor mask")
        after=mask["after"]
        post_won=top(after,choice)
        prior_ok=mask["prior"]==pos-1
        check(after["choice"]==raw["choice"] and choice not in changes and
              all(after[k][0] not in changes and after[k][1]<=raw[k][1] for k in ("first","second"))
              and (after["sha256"]==raw["sha256"])==(not changes),"changed rows")
        for field_name in ("first","second"):
            entry=raw[field_name]
            if entry[0] not in changes:
                check(entry in (after["first"],after["second"]),"unmasked top2 changed")
        masked=raw["first"][0] in changes
        eos=raw["first"][0] in stops
    return dict(output=pos,event=event._asdict(),scores=field,raw_max=raw_won,post_max=post_won,
                prior_matches_http=prior_ok,raw_first_masked=masked,raw_first_eos=eos)


def evidence(ctx,owner,arm):
    """Use only with an arm already bound by audit_observe.arm and its own stack audit."""
    check(arm["summary"]["owner"]==owner.name,"service owner")
    root=owner/"Bobs"
    for key in FC.KEYS:
        req=json.loads(blob(root/"client"/key/"request.json"))
        check(req["temperature"]==0 and req["min_tokens"]==req["max_tokens"]==512
              and req["ignore_eos"] is True,"request policy")
    frames=[]
    for rank in range(4):
        path=root/"q38_observe"/f"sample-{rank}.jsonl"
        raw=blob(path)
        check(sha(raw)==arm["summary"]["trace_sha256"][path.name],"sampler trace")
        for line in raw.splitlines()[1:]:
            r=json.loads(line)
            slots=[j for j,row in enumerate(r["rows"]) if row[0]==ctx.prompt]
            should=rank==0 and r["step"] in STEPS and bool(slots)
            check((r["witness26"] is not None)==should,"unexpected witness coverage")
            if not should:
                continue
            events=[(j,e) for j,e in enumerate(arm["events"][I]) if e.step==r["step"]]
            check(events and events[0][1].slot==slots[0],"observed prompt vs event")
            j,event=events[0]
            choice=OBS.token_hash(arm["rows"][I]["ids"][j:j+1])
            frames.append(frame(r,event,j+1,choice,ctx.stops))
    focus=next((x for x in frames if x["event"]["step"]==STEP),None)
    strict=bool(focus and focus["output"]==POSITION and
                all(focus["event"][k]==v for k,v in dict(slot=11,offset=21,width=12,rows=23,
                    mixed=False,length=2,role="rejected",accepted=False).items()) and
                focus["scores"]["index"]==21 and focus["scores"]["target"] is not None)
    return dict(frames=frames,geometry_match=strict,observed_steps=[r["event"]["step"] for r in frames],
                sampled_all=len(frames)==len(STEPS),
                raw_max_all=all(r["raw_max"] for r in frames),
                processor_verified=bool(frames) and all(
                    (r["post_max"] and r["prior_matches_http"]) if r["scores"]["mask"] else r["raw_max"]
                    for r in frames),focus=focus)


def contrast(left,right):
    x,y=left["scores"],right["scores"]
    head=dict(step=left["event"]["step"],same_event=left["event"]==right["event"],
              same_position=left["output"]==right["output"],
              same_choice=x["raw"]["choice"][0]==y["raw"]["choice"][0],
              same_raw=x["raw"]["sha256"]==y["raw"]["sha256"],
              same_raw_winner=x["raw"]["first"][0]==y["raw"]["first"][0],
              same_raw_top2=all(x["raw"][k]==y["raw"][k] for k in ("first","second")))
    a,b=x["mask"],y["mask"]
    if a and b:
        head.update(same_policy=all(a[k]==b[k] for k in ("changes","stops","minimum","prior")),
                    same_post=a["after"]["sha256"]==b["after"]["sha256"],
                    same_post_winner=a["after"]["first"][0]==b["after"]["first"][0],
                    tied=any(not m["after"]["gap"] for m in (a,b)))
    return head


def pair(parent,child,pa,ba):
    """pa and ba are the two arm reports. No historical run is assigned logits."""
    alignment=n.pair(parent,child)
    lp,rp=pa["evidence"],ba["evidence"]
    ys={x["event"]["step"]:x for x in rp["frames"]}
    detail=[contrast(x,ys[x["event"]["step"]]) for x in lp["frames"] if x["event"]["step"] in ys]
    focus=next((x for x in detail if x["step"]==STEP),None)
    comparable=all(alignment["at_827"].values()) and all(r["diagnostic_context"] for r in (pa,ba))
    if not comparable or not focus or not focus["same_event"]:
        finding="unmatched_context"
    elif focus["same_choice"]:
        finding="no_observed_487_split"
    elif not focus["same_policy"]:
        finding="different_min_tokens_policy"
    elif focus["tied"]:
        finding="post_mask_tie_present"
    elif not focus["same_raw_winner"]:
        finding="winner_already_differs_before_mask"
    elif not focus["same_post_winner"]:
        finding="common_winner_masked_exposes_different_next_choices"
    else:
        finding="unresolved_choice"
    return dict(alignment=alignment,contrasts=detail,comparable=comparable,finding=finding,
                focus=focus,raw_logits_are_not_hidden_states=True,causal_attribution=False)


def historical(helpers):
    ctx,a,b=n.setup(helpers)
    repeat=n.audit(ctx,a,b,ctx.scope/OWNERS["A2"])
    h,p,x,receipt=s.open_native(helpers,s.Q32,None)
    s.configure(h,p,x,receipt,helpers.parent/"tw22stack64")
    s.bind_prior(h,helpers.parent)
    controls=s.inspect(h,h.scope/OWNERS["P"])
    parent=private(s.compare,inspect=lambda *_:controls)(h,p,None,h.scope/OWNERS["P"])
    for filename,doc in (("tw25-na-audit.json",repeat),("tw22-so32-audit.json",parent)):
        original=blob(HERE/filename)
        check(sha(original)==REPORTS[filename] and
              json.loads(json.dumps(doc,allow_nan=False))==json.loads(original),"control replay")
    return dict(P=controls[0],B=b)


def inspect(ctx,a,owner,reference):
    check(owner.name not in OWNERS.values() and owner.parent==ctx.scope,"owner independence")
    inspector=(old if ctx.arm=="B" else s).inspect
    output=private(inspector,expected=expected)(ctx,owner)
    arm=output[0]
    doc=private(s.compare,inspect=lambda *_:output)(ctx,a,None,owner)
    if ctx.arm=="B":
        trace=arm["summary"]["weave"]
        check(trace["route24"]=="full" and trace["observed_full_calls_per_rank"]==16 and
              trace["observed_ba_calls_per_rank"]==0,"unexpected BA or route")
    obs=evidence(ctx,owner,arm)
    prior=n.pair(reference,arm)
    context=bool(prior["exact"] and obs["sampled_all"] and obs["geometry_match"] and
                 obs["processor_verified"] and all(n.prefix(a,arm).values()) and
                 all(doc["gates"][k] for k in ("coverage","gdn_coverage","first_appearance")))
    doc.update(arm=ctx.arm,reference=prior,evidence=obs,diagnostic_context=context,
               historical_logits=False,numerical_gate_passed=False,formal_performance=False,
               free_admission=False,causal_attribution=False,
               audit_source=digest(__file__),original_replay_exact=doc["replay_exact"])
    doc["replay_exact"]=doc["original_replay_exact"] and context and obs["raw_max_all"]
    return doc,arm


def audit(opt,ctx,a):
    refs=historical(opt.helpers)
    doc,arm=inspect(ctx,a,opt.owner,refs[ctx.arm])
    if opt.parent_owner:
        h,native=setup("P",opt.helpers,opt.workspace)
        check(h.keys==ctx.keys and h.prompt==ctx.prompt and h.stops==ctx.stops and
              h.rendered["tw_observe.py"]==ctx.rendered["tw_observe.py"] and
              native["summary"]==a["summary"] and opt.parent_owner!=opt.owner,"pair binding")
        p,prior=inspect(h,native,opt.parent_owner,refs["P"])
        doc["parent"]=p
        doc["paired"]=pair(prior,arm,p,doc)
        doc["replay_exact"]=doc["replay_exact"] and p["replay_exact"] and doc["paired"]["alignment"]["exact"]
    return doc
