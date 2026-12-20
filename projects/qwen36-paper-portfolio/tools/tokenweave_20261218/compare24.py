"""Reopen the A/R native state24 receipts. Compare complete per-rank Q64 prefill paths.

No inference, raw values, token steering or performance credit. The report
separates receipt integrity, replay reproduction and byte-level observations.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
from types import SimpleNamespace as NS

import native24
import state24 as st
from state24 import check, digest, p

HERE=Path(__file__).resolve().parent
PINS={"native24.py":"49624ac8aaef50d20e1e368db6ddcbec1ac083ec3efff7c967bef6261220806d",
      "state24.py":"163ab0afa14c2743e910b55d0f5d88e38d2592e2f42d33314df79bc4e8bc11a7",
      "state24_fx.py":"6d69dfa2a7cb94e7aa81a5d027189653596057a473fbb93c53196c500cee242b"}
# Diagnostic cuts, not an execution order between independent branches.
CUTS=(("initial","conv_in_state"),("norm_in",),("qkv","z","ba"),("a","b","conv_input"),
      ("g","beta","q","k","v","conv_out_state"),("unit_q","unit_k","kernel_initial"),
      ("fla_out","final"),("core","written"),("o_input",))
FIELDS=tuple(k for cut in CUTS for k in cut)
STATES={"initial","kernel_initial","final","written","conv_in_state","conv_out_state"}
OPTIONAL={"norm_in","z","ba","o_input"}
LOC=("slot","offset","conv_slot","conv_offset","ssm_slot","fla_offset")
SAME="same"
DIFF="different"
NA="incomparable"


def snapshot(d,q=None):
    def valid(h):
        return isinstance(h,str) and re.fullmatch("[0-9a-f]{64}",h)
    check(isinstance(d["dtype"],str) and d["dtype"].startswith("torch.") and
          isinstance(d["shape"],list) and d["shape"] and
          all(type(n) is int and n>0 for n in d["shape"]) and valid(d["sha"]),"snapshot ABI")
    check(("grid" in d)==(q is not None),"grid coverage")
    if q is not None:
        grid=d["grid"]
        check(d["shape"][0]==q and isinstance(grid,list) and len(grid)==(q+63)//64 and
              all(valid(h) for h in grid) and (len(grid)>1 or grid[0]==d["sha"]),"cell grid")


def compare(x,y):
    if x is None or y is None:
        return NA,"missing_both" if x is y else "missing_left" if x is None else "missing_right"
    changed=[k for k in ("dtype","shape") if x[k]!=y[k]]
    if changed:
        return NA,"+".join(changed)
    if "grid" in x and "grid" in y:
        check((x["sha"]==y["sha"])==(x["grid"]==y["grid"]),"grid vs whole")
    return (SAME if x["sha"]==y["sha"] else DIFF),None


def geometry(arm,key):
    obs,initial,_=arm
    record=initial["records"][key]
    out={}
    end=0
    for step,frame in enumerate(obs["layout"],1):
        offset=0
        total=sum(v[2] for v in frame)
        for slot,(prompt,start,q,_) in enumerate(frame):
            if prompt==record["prompt"] and start<65536:
                check(start==end and 2<q<=total<=8064 and start+q<=65536,"logical prefill gap")
                out[start]=dict(start=start,q=q,step=step,slot=slot,offset=offset,
                                total=total,width=len(frame))
                end+=q
            offset+=q
    check(end==65536 and [tuple(r[k] for k in ("start","q","slot","offset","total","width"))
                          for r in out.values()]==list(map(tuple,record["history"])),"history")
    return out


def describe(row,loc,key):
    check(row["key"]==key and all(type(row[k]) is int and row[k]==loc[k]
          for k in ("start","q","slot","offset")) and row["has_initial"] is bool(loc["start"])
          and all(type(row[k]) is int and row[k]>=0 for k in LOC),"segment identity")
    q=loc["q"]
    check(all(row[k]+q<=loc["total"] for k in ("conv_offset","fla_offset")),"packed extent")
    fields=set(row["data"])
    required=set(FIELDS)-OPTIONAL
    if not loc["start"]:
        required.remove("conv_in_state")
    check(required<=fields<=required|OPTIONAL,"field coverage")
    for f,d in row["data"].items():
        snapshot(d,None if f in STATES else q)
    return dict(loc,**{k:row[k] for k in LOC},
                aligned64=loc["start"]%64==q%64==0,
                phase64=[(row[k]-loc["start"])%64 for k in ("offset","conv_offset","fla_offset")])


def links(row,previous):
    """Test observed bytes only. In particular there is no FP32 to BF16 conversion here."""
    d=row["data"]
    edges={"qkv_to_conv":(d["qkv"],d["conv_input"]),
           "initial_to_kernel":(d["initial"],d["kernel_initial"]),
           "final_to_written":(d["final"],d["written"]),
           "fla_to_core":(d["fla_out"],d["core"])}
    if previous:
        old=previous["data"]
        edges.update(written_to_initial=(old["written"],d["initial"]),
                     final_to_initial=(old["final"],d["initial"]),
                     conv_slice_carry=(old["conv_out_state"],d["conv_in_state"]))
    out={}
    for name,(left,right) in edges.items():
        state,reason=compare(left,right)
        out[name]=state if not reason else state+"_"+reason
    return out


def cells(x,y,locs):
    changed=[i for i,(l,r) in enumerate(zip(x["grid"],y["grid"])) if l!=r]
    r=locs[0]
    start=r["start"]+64*changed[0]
    return dict(first_cell=changed[0],different_cells=len(changed),cells=len(x["grid"]),
                prompt_range=[start,min(start+64,r["start"]+r["q"])],
                absolute_aligned=start%64==0,full_cell=r["q"]-64*changed[0]>=64,
                raw_rows=[t["offset"]+64*changed[0] for t in locs],
                fla_rows=[t["fla_offset"]+64*changed[0] for t in locs])


def segment(rows,locs,counts,history_same):
    changed={}
    excluded={}
    for f in FIELDS:
        if f=="conv_in_state" and locs[0]["start"]==0:
            continue
        x,y=(r["data"].get(f) for r in rows)
        status,reason=compare(x,y)
        totals=counts.setdefault(f,Counter())
        totals[status]+=1
        if status==NA:
            excluded[f]=reason
        elif status==DIFF:
            changed[f]=None if f in STATES else cells(x,y,locs)
            if changed[f]:
                totals["different_cells"]+=changed[f]["different_cells"]
        if status!=NA and f not in STATES:
            totals["compared_cells"]+=len(x["grid"])
    first=next(([f for f in cut if f in changed] for cut in CUTS if any(f in changed for f in cut)),[])
    starts=[d["prompt_range"][0] for d in changed.values() if d]
    earliest=min(starts) if starts else None
    return dict(start=locs[0]["start"],q=locs[0]["q"],same_logical_prefix=history_same,
                first_cut=first,first_grid_start=earliest,
                first_grid_fields=[f for f,d in changed.items() if d and d["prompt_range"][0]==earliest],
                changed=changed,incomparable=excluded)


def trace_pair(records,geometries,key,rank):
    paths=[]
    summaries=[]
    links_count=[]
    formats={}
    for side,(rec,geo) in enumerate(zip(records,geometries)):
        steps={}
        prev=None
        count={}
        for start,loc in geo.items():
            row=rec[rank][key,start]
            pos=describe(row,loc,key)
            for f,d in row["data"].items():
                shape=d["shape"] if f in STATES else ["q",*d["shape"][1:]]
                desc=d["dtype"]+"["+",".join(map(str,shape))+"]"
                formats.setdefault(f,[set(),set()])[side].add(desc)
            chain=links(row,prev)
            for name,value in chain.items():
                count.setdefault(name,Counter())[value]+=1
            steps[start]=dict(pos,links=chain)
            prev=row
        paths.append(steps)
        summaries.append(list(steps.values()))
        links_count.append(count)
    different=[]
    excluded=[]
    counts={}
    first=None
    prefix=True
    for start in sorted(set(paths[0])|set(paths[1])):
        locs=[d.get(start) for d in paths]
        if None in locs or locs[0]["q"]!=locs[1]["q"]:
            prefix=False
            excluded.append(dict(start=start,q=[r["q"] if r else None for r in locs]))
            continue
        item=segment([r[rank][key,start] for r in records],locs,counts,prefix)
        if item["changed"] and first is None:
            prev=[next((v for v in path if v["start"]+v["q"]==start),None) for path in summaries]
            first=dict(item,locations=locs,previous=prev)
        different.append(item)
    return dict(rank=rank,physical=rank+2,same_all_chunks=prefix,
                field_formats={f:[sorted(v) for v in sides] for f,sides in formats.items()},
                incomparable_chunks=excluded,first_difference=first,
                per_field=counts,links=links_count,segments=different,paths=summaries)

def paired_setup(helpers,frozen):
    """Adapt pressure02 once. Give each sealed setup a fresh namespace."""
    check(Path(st.__file__).resolve()==HERE/"state24.py" and native24.st is st and
          Path(native24.__file__).resolve()==HERE/"native24.py" and
          all(digest(HERE/k)==v for k,v in PINS.items()),"state source drift")
    base=p.setup(helpers,frozen)
    original,stage=base.mp,base.mp.stage
    arms={}
    def clone(h,f):
        check((h,f)==(helpers,frozen),"different inputs")
        return NS(**vars(base))
    for label in ("A","R"):
        proxy=NS(**vars(p))
        proxy.setup=clone
        setup=st.private(st.setup,p=proxy)
        arms[label]=setup(helpers,frozen,label)
        ctx=arms[label][0]
        check(base.mp is original and original.stage is stage and ctx is not base and
              ctx.mp is not original and ctx.binding["arm"]==label,"base context mutation")
    a,r=(parts[0] for parts in arms.values())
    check(a is not r and a.mp is not r.mp and a.mp.stage is not r.mp.stage,"shared arm context")
    return arms


def plan(helpers,frozen):
    bindings={}
    for label,(ctx,_,expected,_) in paired_setup(helpers,frozen).items():
        entry,_=expected(ctx,Path("/plan/Aobs"),"Aobs",1)
        bindings[label]=dict(source=ctx.binding["source"],launcher=entry["launcher_sha"],
                             plugins=entry["plugin_hashes"])
    return dict(plan_only=True,arms=bindings,pins=PINS,source_file=digest(__file__))


def reopen(parts,label,owner,report):
    ctx,ref,_,inspect=parts
    # state24.audit consumes this same reopened arm, including the original projection.
    new=inspect(ctx,owner)
    audit,records=native24.audit(ctx,ref,lambda *_:new,owner)
    raw=p.blob(report)
    check(raw==(json.dumps(audit,sort_keys=True,allow_nan=False)+"\n").encode(),"receipt drift "+label)
    check(audit["owner"]==owner.name and audit["prior_order"]["arm"]==label and
          audit["roles"]==["Aobs","Aobs"] and audit["auditor"]==PINS["native24.py"] and
          audit["reproduced"]==all(audit["gates"].values()),"arm identity")
    observations=audit["state"]["traces"]
    for trace,pin in observations.items():
        check(digest(owner/"Aobs"/"state24"/trace)==pin,"changed state trace")
    check(len(records)==4 and all({k for k,_ in r}==set(st.WANTED) for r in records),"state coverage")
    return new,records,dict(owner=owner.name,report_sha256=st.sha(raw),state_traces=observations,
                            gates=audit["gates"],reproduced=audit["reproduced"]),audit["state"]["heads"]


def summarize(arms,records):
    projections=st.prev.all_rows(arms[0][2],arms[1][2])
    out={}
    for key in st.WANTED:
        index=st.prev.KEYS.index(key)
        info=[x[1]["records"][key] for x in arms]
        check(info[0]["prompt"]==info[1]["prompt"],"request identity")
        geo=[geometry(a,key) for a in arms]
        for rec,g in zip(records,geo):
            check(all({s for k,s in r if k==key}==set(g) for r in rec),"slot coverage")
        ranks=[trace_pair(records,geo,key,i) for i in range(4)]
        candidates=[(v["rank"],v["first_difference"]) for v in ranks if v["first_difference"]]
        start=min((r["start"] for _,r in candidates),default=None)
        first=[dict(rank=i,cut=r["first_cut"],grid_start=r["first_grid_start"],
                    grid_fields=r["first_grid_fields"],
                    different_cells={f:d["different_cells"] for f,d in r["changed"].items() if d})
               for i,r in candidates if r["start"]==start]
        pos=projections["requests"][key]
        anchors={n:diff for n,diff in zip(st.prev.ANCHORS,pos["input_diff_ranks"]) if diff}
        diff=p.free.obs.fc.first_diff(*(x[0]["rows"][index]["ids"] for x in arms))
        out[key]=dict(output_first_diff=diff,same_first_logits=info[0]["logits"]==info[1]["logits"],
                      same_all_chunks=ranks[0]["same_all_chunks"],first_segment_start=start,
                      first=first,projection_input_diff_ranks=anchors,ranks=ranks)
    return out


def weights(left,right):
    out=[]
    check(len(left)==len(right)==4,"weight rank inventory")
    for a,b in zip(left,right):
        row={}
        for layer in ("4","20"):
            x,y=a["ba"][layer],b["ba"][layer]
            snapshot(x)
            snapshot(y)
            status,reason=compare(x,y)
            row[layer]=dict(bytes=status,reason=reason,formats=[x["format"],y["format"]])
        out.append(row)
    return out


def audit(opt):
    check(opt.control!=opt.replay and opt.report!=opt.replay_report,"owner reuse")
    contexts=paired_setup(opt.helpers,opt.frozen)
    a=reopen(contexts["A"],"A",opt.control,opt.report)
    r=reopen(contexts["R"],"R",opt.replay,opt.replay_report)
    for k in ("release","pid"):
        check(a[0][0][k]!=r[0][0][k],"run independence")
    check(a[0][0]["summary"]["sse_set_sha256"]!=r[0][0]["summary"]["sse_set_sha256"],
          "transport independence")
    reproduced=a[2]["reproduced"] and r[2]["reproduced"]
    return dict(arms=["A","R"],receipts=[a[2],r[2]],pins=PINS,source_file=digest(__file__),
                reproduced_both=reproduced,
                scope="both_native_replays_reproduced" if reproduced else "observed_replays_only",
                requests=summarize([a[0],r[0]],[a[1],r[1]]),ba_heads=weights(a[3],r[3]),
                layer=0,cuts=CUTS,prompt_positions_zero_based=True,output_positions_one_based=True,
                ranges_half_open=True,cell_size=64,cell_origin="segment start",
                phase64_order=["offset","conv_offset","fla_offset"],
                rule="All present comparable fields absent from changed are equal. First cut is diagnostic.",
                conv_scope="Only captured states[slot,:3] bytes. Layout and complete carry not inferred.",
                state_scope="No dtype conversion. No row attribution for state digests.",
                numerical_gate_passed=False,formal_performance=False,causal_attribution=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan",action="store_true")
    for name in ("helpers","frozen","control","replay","report","replay-report"):
        parser.add_argument("--"+name,required=name in ("helpers","frozen"),
                            type=lambda v:Path(v).resolve(strict=True))
    opt=parser.parse_args()
    paths=(opt.control,opt.replay,opt.report,opt.replay_report)
    if opt.plan:
        check(not any(paths),"plan takes only helpers and frozen")
        print(json.dumps(plan(opt.helpers,opt.frozen),sort_keys=True,allow_nan=False))
        return
    check(all(paths),"both owners and reports required")
    result=audit(opt)
    print(json.dumps(result,sort_keys=True,allow_nan=False))
    if not result["reproduced_both"]:
        raise SystemExit(2)


if __name__=="__main__":
    main()
