"""Read-only Q32 free-schedule comparisons. No worker or scheduler replacement.

A1/A2 have engine totals and SSE only. Actual row histories require audited
observation arms. A comparison by service ordinal is descriptive only and
never replaces comparisons of identical requests or modifies dispatch.
"""
import argparse
from collections import Counter, namedtuple
import json
from pathlib import Path

import audit_observe as observed
import free21 as shadow
import free21_witness as witness
import free_compare as fc
from q64_audit import check, closed, digest, read

LENGTH=32768
B_OBS="tw19-obs32b.PHAZrmTx"
FIELDS=("chunk","slot","offset","geometry","service_step","member_set","member_order",
        "worker_shape","local","draft","packet_index","zone12_same_n")
Row=namedtuple("Row","step start q slot offset geometry members shapes count")


def engine_pair(a,b):
    """Compare measured iteration ordinals after independent warmup removal."""
    left,right=a["steps"],b["steps"]
    cut=fc.first_diff(left,right)
    def frame(steps):
        return list(steps[cut-1]) if cut is not None and cut<=len(steps) else None
    def column(index):
        return fc.first_diff([r[index] for r in left],[r[index] for r in right])
    return dict(measured_steps=[len(left),len(right)],first_geometry=cut,
                at_first_geometry=[frame(left),frame(right)],
                by_field={k:column(i) for i,k in enumerate(
                    ("context_requests","context_tokens","generation_requests","generation_tokens"))})


def native(scope):
    arms=[]
    for role,(name,pin,sse) in witness.NATIVE.items():
        path=scope/name
        closed(path)
        doc=fc.load(path,role)
        check(doc["info"]["plan_sha256"]==pin and doc["info"]["sse_set_sha256"]==sse,
              "native archive drift")
        arms.append(doc)
    a,b=arms
    check(a["ident"]==b["ident"] and a["ident"][0]==LENGTH and a["release"]!=b["release"]
          and a["pid"]!=b["pid"] and all((x["request"],x["cached"])==(y["request"],y["cached"])
          for x,y in zip(a["rows"],b["rows"])),"independence or native setup")
    return dict(owners=[a["info"]["owner"],b["info"]["owner"]],actual_worker_positions=False,
                engine=engine_pair(a,b),http=fc.pair(a,b,False))


def paths(arm,keys,length):
    """Construct only from measured trace rows. No matching by arrival time."""
    offset=len(arm["layout"])-len(arm["steps"])
    check(offset>0 and len(set(keys))==len(keys),"warmup or identity")
    pre={k:[] for k in keys}
    slabs=[]
    ordinal=[]
    for step,(rows,geometry) in enumerate(zip(arm["layout"][offset:],arm["steps"]),1):
        ids=tuple(r[0] for r in rows)
        shapes=tuple(tuple(r[1:]) for r in rows)
        check(len(ids)==len(set(ids)) and observed.geometry(rows,length)==geometry,
              "worker-engine disagreement")
        pos=0
        slab=[]
        for slot,(key,start,q,count) in enumerate(rows):
            check(key in pre and q>0,"row identity")
            r=Row(step,start,q,slot,pos,geometry,ids,shapes,count)
            if start<length:
                check(not count and start+q<=length,"prefill overflow")
                if not pre[key]:
                    ordinal.append(key)
                else:
                    last=pre[key][-1]
                    check(start==last.start+last.q,"prefill gap")
                pre[key].append(r)
            slab.append(r)
            pos+=q
        slabs.append(slab)
    check(len(ordinal)==len(keys),"unobserved prompt")
    for i,k in enumerate(keys,2):
        check(pre[k][0].start==(arm["rows"][i]["cached"] or 0) and
              pre[k][-1].start+pre[k][-1].q==length,"APC or final prefill position")
    return dict(prefill=pre,slabs=slabs,order=ordinal,warmup=offset)


def recipes(a,b,keys):
    """Ordinal means first observed prefill step and worker slot, not arrival."""
    def shape(group,k,full):
        return [(r.start,r.q,r.slot,r.offset,r.geometry) if full else (r.start,r.q)
                for r in group["prefill"][k]]
    def same(pairs,full):
        return sum(shape(a,i,full)==shape(b,j,full) for i,j in pairs)
    return dict(same_prompt_at_ordinal=sum(i==j for i,j in zip(a["order"],b["order"])),
                same_chunks_by_prompt=same(zip(keys,keys),False),
                same_chunks_by_ordinal=same(zip(a["order"],b["order"]),False),
                same_local_shape_by_prompt=same(zip(keys,keys),True),
                same_local_shape_by_ordinal=same(zip(a["order"],b["order"]),True))


def overlap(left,right,length):
    """Intersect by absolute prompt token. Do not zip unequal chunk sequences."""
    i=j=0
    pos=left[0].start
    check(pos==right[0].start,"unequal APC")
    while pos<length:
        x,y=left[i],right[j]
        end=min(x.start+x.q,y.start+y.q)
        check(x.start<=pos and y.start<=pos<end,"misaligned prefill coverage")
        yield pos,end,x,y
        i+=int(x.start+x.q==end)
        j+=int(y.start+y.q==end)
        pos=end
    check(i==len(left) and j==len(right),"unmatched prefill suffix")


def placement(r,delta):
    return [r.step,r.start,r.q,r.slot,r.offset+delta,*r.geometry]


def zone_cut(x,y,lo,hi):
    """12 equal row intervals are an existing hypothesis, not a kernel trace."""
    p,c,d,g=x.geometry
    n=c+g
    if not (p and d and y.geometry[0] and y.geometry[2] and
            max(row[1] for row in x.shapes)>256 and max(row[1] for row in y.shapes)>256 and
            n==y.geometry[1]+y.geometry[3] and 7168<=n<=8064 and n%2==0):
        return None
    a=x.offset+lo-x.start
    b=y.offset+lo-y.start
    if a==b:
        return None
    for i in range(hi-lo):
        s,t=a+i,b+i
        u,v=s*12//n,t*12//n
        if u!=v and u==((s+1)*12-1)//n and v==((t+1)*12-1)//n:
            return lo+i
    return None


def dispatch(path,k,event,length):
    j=event.step-path["warmup"]-1
    check(0<=j<len(path["slabs"]) and 0<=event.slot<len(path["slabs"][j]),"sampler position")
    r=path["slabs"][j][event.slot]
    bonus=int(event.role=="bonus")
    check(r.members[event.slot]==k and r.start>=length and r.q==r.count+1 and bonus<r.q
          and (event.start,event.length,event.offset)==(r.start,r.q,r.offset),"event-row mismatch")
    return r,bonus


def compare_one(a,b,k,xev,yev,diff,length):
    """Consult scheduling inputs through sampling the first differing token.

    Acceptance, output IDs, and packet widths at the mismatch are never used
    as prior scheduling conditions. For a bonus use the preceding draft row.
    """
    first={}
    def observe(phase,index,x,y,dx,dy):
        here=[phase,index]
        left=placement(x,dx)
        right=placement(y,dy)
        def note(key,condition):
            if condition and key not in first:
                first[key]=here
        note("chunk",left[1:3]!=right[1:3])
        note("slot",x.slot!=y.slot)
        note("offset",left[4]!=right[4])
        note("geometry",x.geometry!=y.geometry)
        note("service_step",x.step!=y.step)
        if x.members!=y.members:
            note("member_set",set(x.members)!=set(y.members))
            note("member_order",set(x.members)==set(y.members))
        note("worker_shape",x.shapes!=y.shapes)
        if left[1:]!=right[1:] and "local" not in first:
            first["local"]=here
            first["at_local"]=[left,right]
    for lo,hi,x,y in overlap(a["prefill"][k],b["prefill"][k],length):
        observe("input",lo,x,y,lo-x.start,lo-y.start)
        if "zone12_same_n" not in first:
            position=zone_cut(x,y,lo,hi)
            if position is not None:
                first["zone12_same_n"]=["input",position]
    check(len(xev)==len(yev)==512 and (diff is None or 1<=diff<=512),"event horizon")
    for j in range(1,diff or 512):
        x,dx=dispatch(a,k,xev[j],length)
        y,dy=dispatch(b,k,yev[j],length)
        check(x.start+dx==y.start+dy==length+j-1,"decode prefix misalignment")
        observe("output",j+1,x,y,dx,dy)
        if dx!=dy:
            first.setdefault("packet_index",["output",j+1])
        if xev[j-dx].draft!=yev[j-dy].draft:
            first.setdefault("draft",["output",j+1])
    return first


def analyze(a,b,keys,detail=False):
    check(len(keys)==32 and len(a["rows"])==len(b["rows"])==34 and
          all((x["request"],x["cached"])==(y["request"],y["cached"]) for x,y in zip(a["rows"],b["rows"]))
          and a["summary"]["sse_set_sha256"]!=b["summary"]["sse_set_sha256"],"inputs or arm reuse")
    u,v=paths(a,keys,LENGTH),paths(b,keys,LENGTH)
    groups={name:{k:Counter() for k in FIELDS} for name in ("exact","diverged")}
    details={}
    count=Counter()
    for i,k in enumerate(keys,2):
        cut=fc.first_diff(a["rows"][i]["ids"],b["rows"][i]["ids"])
        label="exact" if cut is None else "diverged"
        count[label]+=1
        first=compare_one(u,v,k,a["events"][i],b["events"][i],cut,LENGTH)
        for field in FIELDS:
            pos=first.get(field)
            bucket=("unchanged" if pos is None else "prefill" if pos[0]=="input"
                    else "at_first_mismatch" if cut==pos[1] else "decode_before_cut")
            groups[label][field][bucket]+=1
        if detail:
            details[fc.KEYS[i]]=dict(first_mismatch=cut,first_schedule_changes=first)
    layouts=[arm["layout"][path["warmup"]:] for arm,path in ((a,u),(b,v))]
    shapes=[[[r[1:] for r in rows] for rows in layout] for layout in layouts]
    check(count["exact"]+count["diverged"]==32,"missing comparison")
    result=dict(owners=[a["summary"]["owner"],b["summary"]["owner"]],
                trace_sha256=[arm["summary"]["trace_sha256"] for arm in (a,b)],
                actual_worker_positions=True,engine=engine_pair(a,b),
                first_worker_layout=fc.first_diff(*layouts),first_worker_shape=fc.first_diff(*shapes),
                measured_exact=count["exact"],diverged=count["diverged"],
                prefill=recipes(u,v,keys),first_change_by_outcome=groups)
    if detail:
        result.update(requests=details,placement_fields=["measured_step","block_start","q","slot",
                      "effective_row_offset","prefill_count","context_rows","decode_count","decode_rows"])
    return result


def shadow_rows(ctx,a,owner):
    doc=shadow.audit(ctx,a,owner)
    check(doc["raw_sampler_coverage_passed"],"shadow sampler verification failed")
    return bind_shadow(ctx,owner,doc)


def bind_shadow(ctx,owner,doc):
    """Bind the physical rows only. A score audit is separate and mandatory for replay."""
    summary=doc["Bobs"]
    root=owner/"Bobs"
    rows=witness.streams(ctx,root)
    check(witness.signature(rows)==summary["sse_set_sha256"],"shadow stream changed")
    frames,_,pins=observed.trace(root/"q38_observe",LENGTH,ctx.rendered["tw_observe.py"])
    check(pins==summary["trace_sha256"],"shadow observations changed")
    cases={observed.token_hash(p):r for p,r in zip(ctx.prompts,rows)}
    log="\n".join((root/f"server.{k}").read_text(errors="replace") for k in ("stdout","stderr"))
    series=[tuple(map(int,m)) for m in fc.FRAME.findall(log)]
    check(series and all(y[0]==x[0]+1 for x,y in zip(series,series[1:])),"engine continuity")
    events,_,steps,counts=observed.bind(frames,cases,LENGTH,[x[1:] for x in series])
    check(all(summary[k]==v for k,v in counts.items()),"shadow summary changed")
    return dict(rows=rows,events=list(events.values()),steps=steps,summary=summary,
                layout=[f["rows"] for f in frames])


def replay(helpers,owner=None,aobs=None,detail=False):
    check(not (owner and aobs),"one comparison target")
    ctx=shadow.base.setup(helpers,LENGTH,None)
    report=helpers.parent/"tw19obs"/"tw19-obs32b-audit.json"
    check(digest(report)==shadow.CONTROL_REPORT,"historical report drift")
    ref=read(report)
    a=observed.arm(ctx,ctx.scope/shadow.CONTROL_OWNER,"Aobs")
    check(ref["Aobs"]==json.loads(json.dumps(a["summary"])),"native observer changed")
    if owner:
        ctx=shadow.configure(ctx,helpers.parent/"tw19altlive")
        b=shadow_rows(ctx,a,owner)
        role="native_return_shadow"
    elif aobs:
        b=observed.arm(ctx,aobs,"Aobs")
        role="second_native_observer"
    else:
        # The older observer's plugin files live with that deployment.
        folder = helpers.parent/"tw19obs"
        check(digest(folder/"mp_run.py") == digest(Path(ctx.mp.__file__)), "runner drift")
        ctx.mp.HERE = folder
        b=observed.arm(ctx,ctx.scope/B_OBS,"Bobs")
        check(ref["Bobs"]==json.loads(json.dumps(b["summary"])),"historical Bobs changed")
        role="historical_TokenWeave"
    keys=[observed.token_hash(p) for p in ctx.prompts[2:]]
    return dict(native_A1_A2=native(ctx.scope),observed_target=role,
                observed=analyze(a,b,keys,detail),bs=32,length=LENGTH,output=512,
                input_base=0,output_base=1,measured_step_base=1,slot_base=0,offset_base=0,
                formal_performance=False,numerical_gate_passed=False,same_schedule_certified=False,
                causal_attribution=False,
                limitations=["Uninstrumented native engine totals do not identify worker rows.",
                             "Worker observations can alter timing. The 12-zone label is a hypothesis.",
                             "Ordinal comparisons never replace exact per-request token comparisons."])


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--helpers",required=True,type=Path)
    target=parser.add_mutually_exclusive_group()
    target.add_argument("--owner",type=Path,help="closed free21 native-return owner")
    target.add_argument("--aobs",type=Path,help="closed second free Aobs owner")
    parser.add_argument("--detail",action="store_true")
    args=parser.parse_args()
    result=replay(args.helpers.resolve(strict=True),
                  args.owner.resolve(strict=True) if args.owner else None,
                  args.aobs.resolve(strict=True) if args.aobs else None,args.detail)
    print(json.dumps(result,sort_keys=True,separators=(",",":"),allow_nan=False))


if __name__=="__main__":
    main()
