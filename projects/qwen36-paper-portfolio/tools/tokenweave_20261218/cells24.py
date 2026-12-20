"""Audit Q64 logical cells and inferred nonspec placement from the tw23 triangle.

Same CLI and input receipts as chunks23.py. See SamePath arXiv:2612.11575
section 4.2. The sampler sees MTP1 counts, not GDN indices, padding or tiles.
All filtered positions here are conditional stable partitions of whole slots.
No tensors, token IDs, fingerprints, admission changes or NPU access.
"""
from collections import Counter, namedtuple
from pathlib import Path

import chunks23 as c
from chunks23 import p, check, digest, KEYS, ANCHORS

CHUNKS="2b66d88e51c194405841d6eb45dad2e590d3174bfcb6537ed24746587b3b60f8"
UNITS=(64,128)
VIEWS=("observed","drop_drafted","drop_decode")
Cell=namedtuple("Cell","step start q observed drop_drafted drop_decode")
Shape=namedtuple("Shape","offset rows slot width lengths")
LENGTH=65536


def frame_cells(frame,step):
    """Stable offsets in the sampler and two alternatives for the GDN packing."""
    check(0<len(frame)<=32 and len({r[0] for r in frame})==len(frame),"frame identity")
    for _,s,q,n in frame:
        check(all(type(v) is int for v in (s,q,n)) and s>=0 and q>0 and n in (0,1)
              and (s+q<=LENGTH and n==0 or s>=LENGTH and q==n+1),"MTP1 geometry")
    check(sum(r[2] for r in frame)<=8064,"frame capacity")
    def shapes(selected):
        lengths=tuple(r[2] for r in selected)
        rows=sum(lengths)
        return {r[0]:Shape(sum(lengths[:i]),rows,i,len(lengths),lengths)
                for i,r in enumerate(selected)}
    active=[r for r in frame if r[1]<LENGTH]
    views=(shapes(frame),shapes([r for r in frame if not r[3]]),shapes(active))
    return {k:Cell(step,s,q,*(v[k] for v in views)) for k,s,q,_ in active}


def collect(arm):
    obs,first,grid=arm
    keys={r["prompt"]:k for k,r in first["records"].items()}
    check(len(keys)==34,"identity")
    out={k:[] for k in KEYS}
    for step,frame in enumerate(obs["layout"],1):
        if any(s<LENGTH for _,s,_,_ in frame):
            for prompt,row in frame_cells(frame,step).items():
                out[keys[prompt]].append(row)
    for k,path in out.items():
        history=c.chunks(first["records"][k]["history"])
        check(tuple((r.start,r.q,r.observed.slot,r.observed.offset,r.observed.rows,
                     r.observed.width) for r in path)==history,"sampler vs history")
        for pos in ANCHORS:
            loc=grid[k,pos]["loc"]
            i=c.locate(history,pos,loc)
            check(loc["step"]==path[i].step,"projection step")
    return out


def alignment(paths):
    rows=[r for k in KEYS[2:] for r in paths[k]]
    def unit(n):
        return dict(start_unaligned=sum(bool(r.start%n) for r in rows),
                    length_unaligned=sum(bool(r.q%n) for r in rows),
                    phase_nonzero={v:sum(bool((getattr(r,v).offset-r.start)%n)
                                         for r in rows) for v in VIEWS})
    return dict(prefill_slots=len(rows),mixed_slots=sum(r.observed!=r.drop_decode for r in rows),
                ambiguous_slots=sum(r.drop_drafted!=r.drop_decode for r in rows),
                ambiguous_offsets=sum(r.drop_drafted.offset!=r.drop_decode.offset for r in rows),
                units={n:unit(n) for n in UNITS})


def flags(x,y):
    """Compare prefixes through the whole current chunk. Never use later chunks."""
    def both(fn):
        return tuple(fn(r) for r in x)==tuple(fn(r) for r in y)
    out={}
    for n in UNITS:
        out[f"logical_aligned_{n}"]=all(r.start%n==r.q%n==0 for r in x+y)
    for v in VIEWS:
        def shape(r):
            return getattr(r,v)
        out[v+"_same_offsets"]=both(lambda r:shape(r).offset)
        out[v+"_same_rows"]=both(lambda r:shape(r).rows)
        out[v+"_same_shape"]=both(shape)
        out[v+"_same_current_shape"]=shape(x[-1])==shape(y[-1])
        for n in UNITS:
            out[f"{v}_same_phase_{n}"]=both(lambda r:(shape(r).offset-r.start)%n)
    return out


def placement(r):
    # No prompt fingerprints. Lengths suffice to reconstruct offsets and cu_seqlens.
    return dict(step=r.step,start=r.start,q=r.q,
                **{v:getattr(r,v)._asdict() for v in VIEWS})


def compare(x,y,a,b,key):
    """Counts for the same logical prefix. One anchor contributes once per arm pair."""
    samples=[]
    first=None
    for pos in ANCHORS:
        i=next(i for i,r in enumerate(x) if pos<r.start+r.q)+1
        j=next(j for j,r in enumerate(y) if pos<r.start+r.q)+1
        if [r[1:3] for r in x[:i]]!=[r[1:3] for r in y[:j]]:
            continue
        left,right=a[2][key,pos],b[2][key,pos]
        stage=p.contrast(left,right)["first_observed"]
        match=flags(x[:i],y[:j])
        samples.append((pos,stage,match))
        if stage=="input" and first is None:
            first=dict(pos=pos,through=match,ranks=[
                rank for rank in range(4) if left["inputs"][rank]!=right["inputs"][rank]],
                placements=[placement(x[i-1]),placement(y[j-1])],
                first_different_shape_start={v:next((s.start for s,t in zip(x[:i],y[:j])
                    if getattr(s,v)!=getattr(t,v)),None) for v in VIEWS})
    return samples,first


def totals(samples):
    match={}
    for _,stage,flags_here in samples:
        for name,flag in flags_here.items():
            bucket=match.setdefault(name,Counter(yes=0,input_diff_yes=0))
            bucket["yes"]+=int(flag)
            bucket["input_diff_yes"]+=int(flag and stage=="input")
    return dict(anchors=len(samples),stages=Counter(stage for _,stage,_ in samples),
                through=match)


def decode_events(a,b,i,diff):
    """Controls with equal first logits. Compare shapes through the first different ID."""
    arms=(a,b)
    events=[arm[0]["events"][i] for arm in arms]
    def earliest(fn):
        return next((j for j,(l,r) in enumerate(zip(*events),1)
                     if j<=(diff or 512) and fn(l,0)!=fn(r,1)),None)
    def frame(e,side):
        return arms[side][0]["layout"][e.step-1]
    return dict(own_placement=earliest(lambda e,_:(e.slot,e.offset,e.width,e.rows,
                                                  e.start,e.length,e.mixed)),
                draft=earliest(lambda e,_:e.draft),acceptance=earliest(lambda e,_:e.accepted),
                slot_lengths=earliest(lambda e,s:tuple(q for _,_,q,_ in frame(e,s))),
                batch_positions=earliest(lambda e,s:tuple(r[1:] for r in frame(e,s))))


def pair(a,b,left,right):
    group,complete,controls=[],[],{}
    for i,k in enumerate(KEYS[2:],2):
        x,y=left[k],right[k]
        samples,first=compare(x,y,a,b,k)
        group.extend(samples)
        ra,rb=(arm[1]["records"][k] for arm in (a,b))
        same=ra["logits"]==rb["logits"]
        full=len(samples)==len(ANCHORS)
        if full:
            complete.extend(samples)
        if full or same:
            d=p.free.obs.fc.first_diff(a[0]["rows"][i]["ids"],b[0]["rows"][i]["ids"])
            item=dict(same_all_chunks=full,same_first_logits=same,
                      same_first_hidden=ra["hidden"]==rb["hidden"],output_first_diff=d,
                      same_prefix_input_diffs=[pos for pos,s,_ in samples if s=="input"],
                      first_input=first)
            if same:
                item["first_event_changes"]=decode_events(a,b,i,d)
            controls[k]=item
    return dict(same_through_chunks=totals(group),same_all_chunks=totals(complete),
                same_first_logits=[k for k,v in controls.items() if v["same_first_logits"]],
                controls=controls)


def summarize(arms,classes,matched):
    owners,_=c.triangle.grid(arms)
    paths=[collect(a) for a in arms]
    return dict(owners=owners,arms=["free_native","free_candidate","ordered_native_replay"],
                pairs={k:pair(arms[i],arms[j],paths[i],paths[j]) for k,(i,j) in c.PAIRS.items()},
                arm_alignment=[alignment(t) for t in paths],measured_requests=32,
                warmups_excluded=True,layer=0,prompt_positions_zero_based=list(ANCHORS),
                output_positions_one_based=True,through_includes_current_chunk=True,
                observed="sampler rows before filtering and padding",
                drop_drafted="assume remove every slot with draft count 1 in full",
                drop_decode="assume remove every decode slot including count 0",
                phase="(packed offset - prompt start) modulo cell size",
                shape="offset, rows, slot, width and ordered q lengths",
                gdn_indices_observed=False,causal_attribution=False,
                numerical_gate_passed=False,formal_performance=False)


def audit(opt):
    path=Path(__file__).with_name("chunks23.py").resolve()
    check(Path(c.__file__).resolve()==path and digest(path)==CHUNKS,"chunks source drift")
    examine=p.private(c.audit,summarize=summarize,__file__=__file__)
    return dict(examine(opt),chunks_sha256=CHUNKS)


main=p.private(c.triangle.main,audit=audit,__doc__=__doc__)


if __name__=="__main__":
    main()
