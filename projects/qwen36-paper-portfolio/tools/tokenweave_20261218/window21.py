"""Read-only Q32 common-prefix windows. Never export tokens, scores or row identities."""
import argparse
from collections import Counter
from itertools import combinations
import json
import math
from pathlib import Path

import audit_observe as observed
import free21
import free_compare as fc
import mask21
import sched21
from q64_audit import check, digest, read

HERE=Path(__file__).resolve().parent
FREE="tw21-free.FpkQgSJb"
MASK="tw21-mask.4ReMzm45"
FREE_SHA="b352d046853cc3c9ac86d1758740a2f5c4cfc09110e62452780ebc90d93e1d57"
LEVELS=("local","strong")
WIDTHS=(1,4,16)
CHANGES=("pair","margin","unique_winner","any")
LENGTH=32768


def signature(path,key,events,j):
    """No acceptance or chosen token is part of the conditioning variables."""
    event=events[j]
    r,bonus=sched21.dispatch(path,key,event,LENGTH)
    parent=events[j-bonus]
    check(parent.step==event.step and parent.slot==event.slot and
          (parent.draft is not None)==bool(r.count) and
          r.start+bonus==LENGTH+j-1,"target or bonus attribution")
    local=(r.slot,r.start,r.q,r.offset+bonus,r.geometry,tuple(v[1:] for v in r.shapes),
           bonus,parent.draft)
    return local,(r.shapes,r.members)


def advance(length,prev,current,matches):
    """Count contiguous forward pairs. A bonus is another score in the same forward."""
    if not matches:
        return 0
    if not length or prev is None:
        return 1
    if current==prev:
        return length
    return length+1 if current==(prev[0]+1,prev[1]+1) else 1


def rank_change(left,right):
    a,b,u=left
    c,d,v=right
    check(a!=b and c!=d and math.isfinite(u) and math.isfinite(v) and min(u,v)>=0,
          "invalid top two")
    change=set()
    if {a,b}!={c,d}:
        change.add("pair")
    if u!=v:
        change.add("margin")
    if u>0 and v>0 and a!=c:
        change.add("unique_winner")
    if change:
        change.add("any")
    return change


def ranking(arm,e):
    return arm["rank"][e.step-1][arm["offsets"][e.step-1][e.slot]+int(e.role=="bonus")]


def compare_request(a,b,key,i):
    x,y=[z["events"][i] for z in (a,b)]
    left,right=[z["rows"][i]["ids"] for z in (a,b)]
    check(len(left)==len(right)==len(x)==len(y)==512,"short stream")
    cut=fc.first_diff(left,right)
    limit=cut or 512
    lengths={level:0 for level in LEVELS}
    start={level:None for level in LEVELS}
    first={scope:{} for scope in ("all",*LEVELS)}
    positions={level:Counter() for level in LEVELS}
    steps={level:Counter() for level in LEVELS}
    previous=None
    scored="rank" in a and "rank" in b
    unique=0
    for j in range(limit):
        if j:
            xl,xs=signature(a["path"],key,x,j)
            yl,ys=signature(b["path"],key,y,j)
            current=(x[j].step,y[j].step)
            for level,matches in (("local",xl==yl),("strong",xl==yl and xs==ys)):
                length=advance(lengths[level],previous,current,matches)
                if length==0 or (length==1 and current!=previous):
                    start[level]=j+1 if length else None
                    first[level]={}
                lengths[level]=length
                for size in WIDTHS:
                    if length>=size:
                        positions[level][size]+=1
                        steps[level][size]+=int(current!=previous)
            previous=current
        if scored:
            r,s=ranking(a,x[j]),ranking(b,y[j])
            unique+=int(r[2]>0 and s[2]>0)
            for kind in rank_change(r,s):
                first["all"].setdefault(kind,j+1)
                for level in LEVELS:
                    if lengths[level]:
                        first[level].setdefault(kind,j+1)
    result=dict(first_mismatch=cut,through_output=limit,ending_forwards=lengths,
                window_start=start,positions=positions,forward_pairs=steps)
    if scored:
        result.update(first_rank_change=first,both_unique=unique)
    return result


def summarize(rows,detail):
    cuts=[r for r in rows if r["first_mismatch"] is not None]
    decode=[r for r in cuts if r["first_mismatch"]>1]
    result=dict(requests=len(rows),measured_exact=len(rows)-len(cuts),first_mismatches=len(cuts),
                decode_first_mismatches=len(decode),prefill_first_mismatches=len(cuts)-len(decode),
                decode_positions_through_cut=sum(r["through_output"]-1 for r in rows))
    for level in LEVELS:
        by_size={}
        for size in WIDTHS:
            by_size[str(size)]=dict(
                matched_decode_positions=sum(r["positions"][level][size] for r in rows),
                matched_forward_pairs=sum(r["forward_pairs"][level][size] for r in rows),
                requests_with_window=sum(r["positions"][level][size]>0 for r in rows),
                first_mismatches_in_window=sum(r["ending_forwards"][level]>=size for r in decode))
        result[level]=dict(by_forward_count=by_size,
                           longest_at_mismatch=max((r["ending_forwards"][level] for r in decode),default=0))
    scored=[r for r in rows if "first_rank_change" in r]
    check(not scored or len(scored)==len(rows),"partial rank evidence")
    result["rank_available"]=bool(scored)
    if scored:
        ranked=dict(positions_through_cut=sum(r["through_output"] for r in rows),
                    both_unique_positions=sum(r["both_unique"] for r in rows))
        for scope in ("all",*LEVELS):
            eligible=cuts if scope=="all" else [r for r in cuts if r["ending_forwards"][scope]]
            counts={}
            for kind in CHANGES:
                at=[(r["first_rank_change"][scope].get(kind),r["first_mismatch"]) for r in eligible]
                counts[kind]=dict(before=sum(p is not None and p<d for p,d in at),
                                  at=sum(p==d for p,d in at),not_observed=sum(p is None for p,d in at),
                                  earliest_output=min((p for p,d in at if p is not None),default=None))
            ranked[scope]=dict(eligible_first_mismatches=len(eligible),first_changes=counts)
        ranked["exact_requests_with_any_change"]=sum(r["first_mismatch"] is None and
            "any" in r["first_rank_change"]["all"] for r in rows)
        result["raw_top2"]=ranked
    if detail:
        result["cuts"]={key:{k:v for k,v in row.items() if k in
            ("first_mismatch","ending_forwards","window_start","first_rank_change")}
            for key,row in zip(fc.KEYS[2:],rows) if row["first_mismatch"] is not None}
    return result


def compare(a,b,keys,detail=False):
    check(len(keys)==len(set(keys))==32 and len(a["rows"])==len(b["rows"])==34 and
          a["summary"]["sse_set_sha256"]!=b["summary"]["sse_set_sha256"] and
          all((x["request"],x["cached"])==(y["request"],y["cached"])
              for x,y in zip(a["rows"],b["rows"])),"arm reuse or request drift")
    return summarize([compare_request(a,b,k,i) for i,k in enumerate(keys,2)],detail)


def prepare(arm,keys,trace=None):
    item=dict(arm,path=sched21.paths(arm,keys,LENGTH))
    if trace is not None:
        data=trace.read_bytes()
        check(free21.sha(data)==arm["summary"]["trace_sha256"][trace.name],"raw trace drift")
        frames=[json.loads(line) for line in data.splitlines()[1:]]
        check(len(frames)==len(arm["layout"]),"score step coverage")
        item["rank"],item["offsets"]=[],[]
        for step,(frame,rows) in enumerate(zip(frames,arm["layout"]),1):
            offsets=[]
            total=0
            for r in rows:
                offsets.append(total)
                total+=1+r[3]
            check(frame["step"]==step and frame["rows"]==rows and len(frame["ranking"])==total,
                  "raw row alignment")
            item["rank"].append(frame["ranking"])
            item["offsets"].append(offsets)
    return item


def recheck(ctx,a,owner,kind,pin):
    doc=(mask21 if kind=="mask" else free21).audit(ctx,a,owner)
    blob=(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False)+"\n").encode()
    report=free21.sha(blob)
    if pin:
        check(pin==report,"historical "+kind+" audit mismatch")
    arm=sched21.bind_shadow(ctx,owner,doc)
    post=doc.get("native_min_tokens",{}).get("post_target_selection_matches")
    raw=doc["raw_sampler_coverage_passed"]
    return arm,dict(audit_sha256=report,prior_report_sha_checked=bool(pin),
                    original_raw_pass=raw,post_target_selection_matches=post,
                    original_audit_rc=0 if raw and post is not False else 2,
                    raw_other=doc["scores"]["pre_sample_token_rank"].get("other",0))


def replay(helpers,workspace,free=None,mask=None,free_sha=None,mask_sha=None,detail=False):
    ctx,a=free21.setup(helpers)
    ctx_m,a_m=mask21.setup(helpers,workspace)
    check(ctx.scope==ctx_m.scope and a["summary"]==a_m["summary"] and ctx.prompts==ctx_m.prompts,
          "native observation or frozen prompt drift")
    free=(free or ctx.scope/FREE).resolve(strict=True)
    mask=(mask or ctx.scope/MASK).resolve(strict=True)
    check(free.parent==mask.parent==ctx.scope and free!=mask,"owner scope")
    # Original Bobs loaded its plugins from the older observation directory.
    old=free21.base.setup(helpers,LENGTH,None)
    root=helpers.parent/"tw19obs"
    check(old.scope==ctx.scope and digest(root/"mp_run.py")==digest(old.mp.__file__),"old observer")
    old.mp.HERE=root
    b=observed.arm(old,old.scope/sched21.B_OBS,"Bobs")
    historical=root/"tw19-obs32b-audit.json"
    check(digest(historical)==free21.CONTROL_REPORT,"historical report drift")
    original=read(historical)
    for role,arm in (("Aobs",a),("Bobs",b)):
        check(original[role]==json.loads(json.dumps(arm["summary"])),"historical "+role+" changed")
    if free.name==FREE:
        check(free_sha in (None,FREE_SHA),"frozen free report changed")
        free_sha=FREE_SHA
    x,free_status=recheck(ctx,a,free,"free",free_sha)
    y,mask_status=recheck(ctx_m,a_m,mask,"mask",mask_sha)
    keys=[observed.token_hash(p) for p in ctx.prompts[2:]]
    arms={"Aobs":prepare(a,keys),"Bobs":prepare(b,keys),
          "free":prepare(x,keys,free/"Bobs/q38_observe/sample-0.jsonl"),
          "mask":prepare(y,keys,mask/"Bobs/q38_observe/sample-0.jsonl")}
    bindings={name:{k:z["summary"][k] for k in ("owner","plan_sha256","trace_sha256",
              "layout_sha256","sse_set_sha256")} for name,z in arms.items()}
    check(len({z["owner"] for z in bindings.values()})==4,"owner reuse")
    pairs={i+"_"+j:compare(arms[i],arms[j],keys,detail) for i,j in combinations(arms,2)}
    check(pairs["Aobs_Bobs"]["measured_exact"]==original["comparison"]["measured_exact"],
          "historical pair changed")
    return dict(pairs=pairs,bindings=bindings,historical_report_sha256=free21.CONTROL_REPORT,
                raw_diagnostics=dict(free=free_status,mask=mask_status),
                script_sha256=digest(Path(__file__)),scheduler_reader_sha256=digest(sched21.__file__),
                diagnostic_complete=True,numerical_gate_passed=False,same_schedule_certified=False,
                formal_performance=False,causal_attribution=False,output_base=1,
                local="Same current slot, position, block, offset, batch geometry, ordered query and "
                      "draft counts, current draft and packet subrow, in consecutive decode forwards.",
                strong="Local plus all starts and ordered request identities. KV contents unobserved.",
                scope="Only positions through each first differing token. Same forward counted once "
                      "for adjacent target and bonus. Raw top two available for free vs mask only. "
                      "Per-window changes start at the beginning of the ending matched suffix.")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helpers",type=Path,required=True)
    parser.add_argument("--workspace",type=Path,required=True)
    parser.add_argument("--free",type=Path)
    parser.add_argument("--mask",type=Path)
    parser.add_argument("--free-sha")
    parser.add_argument("--mask-sha")
    parser.add_argument("--detail",action="store_true")
    args=parser.parse_args()
    doc=replay(args.helpers.resolve(strict=True),args.workspace.resolve(strict=True),args.free,
               args.mask,args.free_sha,args.mask_sha,args.detail)
    # This return code describes only the read-only window computation.
    # Preserve the original sampler verdicts and return codes in raw_diagnostics.
    print(json.dumps(doc,sort_keys=True,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    main()
