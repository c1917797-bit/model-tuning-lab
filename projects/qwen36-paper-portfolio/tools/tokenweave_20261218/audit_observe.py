"""Audit one or two diagnostic arms, binding worker slots and real MTP1 outcomes."""
import argparse
from collections import Counter, namedtuple
import json
from pathlib import Path
import re

import free_compare as fc
import obs_entry as entry
import q64_audit as svc
from q64_audit import check, digest, read
from tw_observe import digest as token_hash

# slot and offset are zero-based, token positions and sampler steps are one-based.
Event = namedtuple("Event","step slot offset width rows mixed role draft accepted start length")


def trace(folder,length,source):
    frames,heads,pins = [],[],{}
    for rank in range(4):
        path = folder/f"sample-{rank}.jsonl"
        pins[path.name] = digest(path)
        head,*records = [json.loads(x) for x in path.read_bytes().splitlines()]
        check(head["rank"]==head["logical"]==rank and head["physical"]==rank+2 and
              head["source"]==source and head["length"]==length and
              type(head["pid"]) is int and head["pid"]>0 and records,"sampler identity")
        heads.append(head)
        check(not rank or len(records)==len(frames),"TP step count")
        for i,r in enumerate(records):
            check(r["step"]==i+1 and r["rank"]==rank,"sampler continuity")
            if rank:
                check(r["rows"]==frames[i]["rows"] and r["results"] is None,"TP row disagreement")
            else:
                check(isinstance(r["results"],list),"sampler rejected metadata")
                frames.append(r)
    pids = [h["pid"] for h in heads]
    check(len(set(pids))==4,"worker reuse")
    return frames,pids,pins


def geometry(rows,length):
    p = sum(start<length for _,start,_,_ in rows)
    c = sum(q for _,start,q,_ in rows if start<length)
    total = sum(q for _,_,q,_ in rows)
    return p,c,len(rows)-p,total-c


def bind(frames,cases,length,engine):
    """Match every rank-0 sample with the same digest, slot, offsets and SSE packet.

    A prefix chunk ending before the prompt end does not emit a token. Fail on
    unmodeled recomputation instead of folding it into a later acceptance.
    """
    check(len(cases)==34 and len(engine)==len(frames)>0,"request or engine coverage")
    measured = set(list(cases)[2:])
    events = {k:[] for k in cases}
    packets = Counter()
    progress = {k:v["cached"] or 0 for k,v in cases.items()}
    eligible,steps = [],[]
    proposals = accepts = mixed_steps = clipped = 0
    for step,(frame,logged) in enumerate(zip(frames,engine),1):
        rows,results = frame["rows"],frame["results"]
        check(0<len(rows)<=32 and len(rows)==len(results)
              and len({r[0] for r in rows})==len(rows) and all(r[0] in cases for r in rows),
              "unknown, missing or duplicate row")
        p,c,d,g = geometry(rows,length)
        check((p,c,d,g)==logged and 0<c+g<=8064,"worker vs engine geometry")
        mixed = p>0 and d>0
        if any(row[0] in measured for row in rows):
            check(all(row[0] in measured for row in rows),"warm and measured interleave")
            steps.append(logged)
            mixed_steps += int(mixed)
            if mixed and 7168<=c+g<=8064 and (c+g)%2==0 and max(r[2] for r in rows)>256:
                eligible.append(c+g)
        else:
            check(not steps and len(rows)==1,"warmup after measured burst")
        offset = 0
        for slot,((key,start,q,count),result) in enumerate(zip(rows,results)):
            n,accepted,one,all_ids,draft = result
            pos = len(events[key])
            case = cases[key]
            check(q>0 and start>=0 and count in (0,1) and n==1+int(bool(accepted)) and
                  (count==0 and accepted is None and draft is None or
                   count==1 and type(accepted) is bool and isinstance(draft,str)
                   and re.fullmatch("[a-f0-9]{64}",draft) and accepted==(one==draft)),
                  "invalid greedy MTP1 outcome")
            begin = offset
            offset += q
            if start<length:
                check(pos==0 and start==progress[key] and start+q<=length and count==0,
                      "prefill gap, replay or draft")
                progress[key] += q
                if start+q<length:
                    continue
            else:
                check(0<pos<512 and start==length+pos-1 and q==1+count,"decode position")
                if key in measured:
                    proposals += count
                    accepts += int(bool(accepted))
            take = min(n,512-pos)
            check(packets[key]<len(case["widths"]) and case["widths"][packets[key]]==take
                  and token_hash(case["ids"][pos:pos+1])==one
                  and (take==1 and n==2 or token_hash(case["ids"][pos:pos+take])==all_ids),
                  "sampler differs from HTTP")
            packets[key] += 1
            if take<n and key in measured:
                clipped += 1
            for j in range(take):
                role = ("prefill" if start<length else "direct" if not count else
                        "rejected" if not accepted else "bonus" if j else "accepted")
                events[key].append(Event(step,slot,begin,len(rows),c+g,mixed,role,
                                         draft if j==0 else None,accepted if j==0 else None,start,q))
    check(all(len(events[k])==512 and packets[k]==len(cases[k]["widths"]) for k in cases)
          and proposals and mixed_steps and eligible,"incomplete sampled coverage")
    return events,eligible,steps,dict(measured_steps=len(steps),mixed_steps=mixed_steps,
              eligible_steps=len(eligible),measured_drafts=proposals,accepted=accepts,
              clipped_final_bonus=clipped,matched_http_tokens=34*512,measured_tokens=32*512)


def arm(ctx,owner,role):
    owner = owner.resolve(strict=True)
    check(owner.parent==ctx.scope and owner.name!=ctx.baseline,"wrong owner")
    svc.closed(owner)
    root = owner/role
    plan = read(root/"ENTRY_PLAN.json")
    expected,files = entry.expected(ctx,root,role,plan["port"])
    check(plan==expected,"diagnostic launch drift")
    entry.q64.check_site(root,files)
    pid = read(root/"pid.json")
    check(read(root/"cleanup.json")==dict(pid=pid["pid"],server_exit=0),"server cleanup")
    client = root/"client"
    result = read(client/"CLIENT_RESULT.json")
    check(result["arm"]==role and result["diagnostic_only"] is True and not result["error"]
          and len(result["warmups"])==2 and len(result["measured"])==32 and
          result["concurrency"]==32,"client")
    cases = {}
    for i,(key,s,prompt) in enumerate(zip(fc.KEYS,result["warmups"]+result["measured"],ctx.prompts)):
        row = fc.case(client/key,s,ctx.length,i>=2)
        check(read(client/key/"request.json")["prompt"]==prompt,"frozen payload")
        cases[token_hash(prompt)] = row
    rows = list(cases.values())
    release = result["release_ns"]
    check(len(rows)==34 and len({r["response"] for r in rows})==34 and
          fc.sha("".join(r["request"] for r in rows).encode())==fc.INPUTS[ctx.length][1],
          "request set or response identity")
    check(rows[0]["end"]<=rows[1]["submit"]<=rows[1]["end"]<=release<=min(r["submit"] for r in rows[2:])
          and max(r["submit"] for r in rows[2:])<min(r["first"] for r in rows[2:]),"HTTP barrier")
    log = "\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    series = [tuple(map(int,m)) for m in fc.FRAME.findall(log)]
    check(series and all(y[0]==x[0]+1 for x,y in zip(series,series[1:]))
          and "FULL_DECODE_ONLY" in log and re.search("graph captur|capturing.*graph",log,re.I),
          "graph or engine continuity")
    frames,pids,pins = trace(root/"q38_observe",ctx.length,plan["plugin_hashes"]["tw_observe.py"])
    events,hits,steps,summary = bind(frames,cases,ctx.length,[x[1:] for x in series])
    if role=="Bobs":
        summary["weave"] = svc.inspect_workers(root,plan["plugin_hashes"],hits,"measure")
        for rank,p in enumerate(pids):
            path = root/"q38_weave"/f"rank-{rank}.jsonl"
            check(json.loads(path.read_bytes().splitlines()[0])["pid"]==p,"unmatched TW worker")
    else:
        check(not (root/"q38_weave").exists(),"Aobs contains TW evidence")
    layout = [f["rows"] for f in frames]
    summary.update(owner=owner.name,plan_sha256=digest(root/"ENTRY_PLAN.json"),trace_sha256=pins,
                   sse_set_sha256=fc.sha("".join(r["sse"] for r in rows).encode()),
                   layout_sha256=fc.sha(json.dumps(layout,separators=(",",":")).encode()))
    return dict(rows=rows,events=list(events.values()),steps=steps,layout=layout,release=release,
                pid=pid,summary=summary)

def relation(change,diff):
    if diff is None:
        return "exact_changed" if change else "exact_equal"
    return "equal" if change is None else "before" if change<diff else "at" if change==diff else "after"


def comparison(a,b,detail=False):
    check(a["release"]!=b["release"] and a["pid"]!=b["pid"] and
          a["summary"]["sse_set_sha256"]!=b["summary"]["sse_set_sha256"] and
          all((x["request"],x["cached"])==(y["request"],y["cached"]) for x,y in zip(a["rows"],b["rows"])),
          "run independence or APC")
    slots,drafts,decisions,roles,locations,positions = (Counter() for _ in range(6))
    first_slot = Counter()
    samples = {}
    report = fc.pair(a,b,False)
    for i,key in enumerate(fc.KEYS[2:],2):
        x,y = a["events"][i],b["events"][i]
        diff = fc.first_diff(a["rows"][i]["ids"],b["rows"][i]["ids"])
        def changed(attr):
            return next((j for j,(u,v) in enumerate(zip(x,y),1) if getattr(u,attr)!=getattr(v,attr)),None)
        slot = changed("slot")
        draft = changed("draft")
        decision = changed("accepted")
        slots[relation(slot,diff)] += 1
        drafts[relation(draft,diff)] += 1
        decisions[relation(decision,diff)] += 1
        first_slot[("same_" if x[0].slot==y[0].slot else "different_")
                   +("diverged" if diff else "exact")] += 1
        if not diff:
            continue
        u,v = x[diff-1],y[diff-1]
        roles[u.role+"->"+v.role] += 1
        positions[diff%24] += 1
        locations[("same" if u.slot==v.slot else "different")+"_slot_"+
                  ("mixed" if u.mixed or v.mixed else "decode" if diff>1 else "prefill")] += 1
        if detail:
            samples[key] = dict(first_difference=diff,first_slot_change=slot,first_draft_change=draft,
                first_acceptance_change=decision,slots=[u.slot,v.slot],steps=[u.step,v.step],
                query_offsets=[u.offset,v.offset],batch=[u.width,v.width],query_totals=[u.rows,v.rows],
                mixed=[u.mixed,v.mixed],roles=[u.role,v.role],same_draft=u.draft==v.draft)
    report.update(first_sampler_layout_difference=fc.first_diff(a["layout"],b["layout"]),
                  first_emitted_slots=first_slot,slot_relation=slots,draft_relation=drafts,
                  acceptance_relation=decisions,first_difference_roles=roles,
                  first_difference_locations=locations,first_difference_mod24=positions)
    if detail:
        report["differences"]=samples
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    entry.options(parser)
    parser.add_argument("--aobs",required=True,type=Path)
    parser.add_argument("--bobs",type=Path)
    parser.add_argument("--detail",action="store_true")
    args = parser.parse_args()
    ctx = entry.setup(args.helpers,args.length,args.frozen)
    a = arm(ctx,args.aobs,"Aobs")
    result = dict(length=args.length,output=512,bs=32,Aobs=a["summary"],slot_base=0,token_base=1,
                  formal_performance=False,causal_attribution=False,same_schedule_certified=False,
                  numerical_gate_passed=False)
    if args.bobs:
        b = arm(ctx,args.bobs,"Bobs")
        result["Bobs"] = b["summary"]
        result["comparison"] = comparison(a,b,args.detail)
    print(json.dumps(result,sort_keys=True,separators=(",",":")))


if __name__=="__main__":
    main()
