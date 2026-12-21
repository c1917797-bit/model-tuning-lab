"""Reopen q64free27 A/C and optionally q64native27 R, offline. No run path.

Keep prompt/token digests and raw receipts local. Rows, slots and chunks are
zero-based. Output positions and worker steps are one-based. Physical row here
means the unpermuted query in a packed worker batch, never a device address.
"""
import argparse
import json
from pathlib import Path

import q64free27 as z
import q64native27 as n
from q64free27 import KEY,I,LENGTH,check,p

PINS={"q64free27.py":"7e8b6790f95990ba9e3eca601645be00fc6814089b5caee058664110e04a541e",
      "q64native27.py":"5455f41f59aa9386c2bbcb2d380f4852e21aff9173274a713ea43d73d9cdc52d"}
END=LENGTH-1


def geometry(observation):
    """Like compare24.geometry, also handle legal 1/2-row tails and binding to layer 0."""
    (arm,initial,frames),trace=observation
    record=initial["records"][KEY]
    chunks=[]
    end=0
    history=[]
    for step,frame in enumerate(arm["layout"],1):
        pcount,c,d,g=z.OBS.geometry(frame,LENGTH)
        total=c+g
        offset=0
        for slot,(key,start,q,count) in enumerate(frame):
            if key==record["prompt"] and start<LENGTH:
                check(start==end and not count and 0<q<=total<=8064 and start+q<=LENGTH,
                      "non-contiguous or cached prefill")
                history.append((start,q,slot,offset,total,len(frame)))
                chunks.append(dict(step=step,start=start,q=q,slot=slot,offset=offset,
                    total=total,width=len(frame),prefill_slots=pcount,decode_slots=d,
                    decode_rows=g,phase64=(offset-start)%64))
                end+=q
            offset+=q
    check(end==LENGTH and history==list(map(tuple,record["history"])),"history")
    for pos in p.fx.ANCHORS23:
        hit=frames[KEY,pos]
        loc=hit["loc"]
        chunk=next(c for c in chunks if c["start"]<=pos<c["start"]+c["q"])
        row=chunk["offset"]+pos-chunk["start"]
        check(all(loc[k]==chunk[k] for k in ("step","start","q","total","slot"))
              and loc["row"]==row and len(hit["inputs"])==len(hit["local_sums"])==4,
              "wrong anchor or rank extent")
        if loc["split"]:
            check(p.inverse(loc["total"])[row]==(loc["piece"],loc["local"],loc["length"]),
                  "split anchor mapping")
        else:
            check(loc["piece"]==0 and loc["local"]==row and loc["total"]<=loc["length"]<=8064,
                  "native projection padding")
        chunk.setdefault("anchors",[]).append(pos)
    last=chunks[-1]
    row=emission(observation,1)
    check(all(last[k]==record[k]==row[k] for k in ("step","slot","offset","start","q","width"))
          and row["physical_row"]==frames[KEY,END]["loc"]["row"]
          and row["flat"]==record["flat"] and row["score_rows"]==record["score_rows"]
          and row["total"]==record["query_rows"] and row["role"]=="prefill","first placement")
    seen=list(dict.fromkeys(r[0] for frame in arm["layout"] for r in frame))[2:]
    check(len(seen)==32 and trace[0]["position"]==1,"worker scope")
    return dict(first_worker_rank=seen.index(record["prompt"]),chunks=chunks,first=row,
                at_27=emission(observation,z.POSITION))


def emission(observation,position):
    (arm,initial,frames),trace=observation
    score=trace[position-1]
    step,slot=score["step"],score["slot"]
    frame=arm["layout"][step-1]
    key,start,q,count=frame[slot]
    prior=frame[:slot]
    before=sum(r[3] for r in prior)
    off=sum(r[2] for r in prior)
    drafts=sum(r[3] for r in frame)
    total=sum(r[2] for r in frame)
    role=score["role"]
    bonus=int(role=="bonus")
    target=role in ("accepted","rejected")
    flat=slot+before+bonus
    check(key==initial["records"][KEY]["prompt"] and score["position"]==position and
          count==int(target or bonus) and flat==score["flat"] and off==score["offset"] and
          total==score["total_rows"] and q==score["query_count"] and start==score["start"] and
          len(frame)==score["width_batch"],"compressed score placement")
    row=off+(q-1 if role=="prefill" else bonus)
    out=dict(position=position,step=step,role=role,slot=slot,offset=off,start=start,q=q,
             width=len(frame),total=total,physical_row=row,flat=flat,score_rows=len(frame)+drafts,
             target_rows=drafts,target_row=before if target else None,
             bonus_row=slot if drafts and not target else None,mixed=score["mixed"])
    if position==1:
        loc=frames[KEY,END]["loc"]
        out.update(chunk_cell64=(q-1)//64,cell_tail_rows=(q-1)%64+1,packed_cell64=row//64,
                   projection={k:loc[k] for k in ("split","piece","local","length")},
                   projection_padding=None if loc["split"] else loc["length"]-total)
    return out


def anchor_delta(left,right,pos):
    x,y=[obs[0][2][KEY,pos] for obs in (left,right)]
    contrast=p.contrast(x,y)
    def ranks(k):
        return [i for i in range(4) if x[k][i]!=y[k][i]]
    return dict(position=pos,first_observed=contrast["first_observed"],
                input_ranks_changed=ranks("inputs"),local_ranks_changed=ranks("local_sums"),
                reduced_equal=contrast["same_reduced"],placement_equal=x["loc"]==y["loc"])


def pair(left,right,lg,rg):
    scan=z.scan(left,right)
    first=scan["first_difference"]
    x,y=lg["chunks"],rg["chunks"]
    def earliest(test):
        return next((i for i in range(max(len(x),len(y))) if i>=min(len(x),len(y))
                     or not test(x[i],y[i])),None)
    def eq(a,b):
        return all(a[k]==b[k] for k in ("start","q"))
    layouts=[obs[0][0]["layout"] for obs in (left,right)]
    def rows(i,c):
        return layouts[i][c["step"]-1]
    chunk=earliest(eq)
    frame=earliest(lambda a,b:rows(0,a)==rows(1,b))
    anchors=[anchor_delta(left,right,pos) for pos in p.fx.ANCHORS23]
    changed=next((r for r in anchors if r["first_observed"]!="equal"),None)
    def scores(j):
        a,b=[obs[1][j-1] for obs in (left,right)]
        keys=("high","second","margin","selected")
        return dict(position=j,same_earlier_outputs=first is None or j<=first,
            equal={k:a[k]==b[k] for k in ("hidden","logits","draft","accepted","role",
                                           "prefix","choice","top1","top2")},
            left={k:a[k] for k in keys},right={k:b[k] for k in keys},
            right_minus_left={k:b[k]-a[k] for k in keys},
            same_worker_layout=rows(0,a)==rows(1,b))
    indices=sorted({1,z.POSITION}|({first} if first and first<=z.LIMIT else set()))
    return dict(first_output_difference=first,first_different_chunk_boundary=chunk,
                first_different_chunk_placement=earliest(lambda a,b:a==b),
                first_different_chunk_input_layout=frame,prefill_layout_equal=frame is None,
                sparse_anchors=len(anchors),first_changed_anchor=changed,last_anchor=anchors[-1],
                first_changes_through_split=scan["per_request_prefix_first_changes"],
                scores=[scores(j) for j in indices],causal_attribution=False)


def audit(opt):
    for mod in (z,n):
        path=z.HERE/(mod.__name__+".py")
        check(Path(mod.__file__).resolve()==path and z.digest(path)==PINS[path.name],"source drift")
    check(len({opt.control,opt.candidate,opt.ordered})==3,"owner identity")
    ctx,receipts=z.setup(opt.helpers,opt.frozen,opt.coverage_pin)
    a=z.inspect(ctx,opt.control,"Aobs",receipts)
    if opt.ordered:
        native,c=n.prepare(ctx,opt.candidate,receipts)
    else:
        c=z.inspect(ctx,opt.candidate,"Bobs",receipts)
    full=p.compare(a[0],c[0])["full"]
    ga,gc=geometry(a),geometry(c)
    out=dict(request=KEY,length=LENGTH,limit=z.LIMIT,chunk_slot_row_base=0,position_step_base=1,
             A=ga,C=gc,A_C=pair(a,c,ga,gc),covered_C=n.covered(c),
             free_exact={k:full[k] for k in ("warm_exact","measured_exact")},
             numerical_gate_passed=False,formal=False,formal_performance=False,
             causal_attribution=False,prior_state_observed=False)
    if opt.ordered:
        r=n.inspect(native,opt.ordered)
        result=n.compare(native,c,r)
        gr=geometry(r)
        out.update(R=gr,R_C=pair(r,c,gr,gc),A_R=pair(a,r,ga,gr),
                   replay_exact=result["replay_exact"],replay_gates=result["gates"])
    return out


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("helpers","frozen","control","candidate","ordered"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),required=name!="ordered")
    cli.add_argument("--coverage-pin",required=True)
    opt=cli.parse_args()
    print(json.dumps(audit(opt),sort_keys=True,allow_nan=False))
