"""Offline Q32 request-20 placement. Validated sampler rows, never raw tensors or IDs.

python3 -B geometry27.py --helpers D/pressure02 --control FREE_A --candidate FREE_C
Optionally add --native ORDERED_A for the q32native27 service. No new generation.
"""
import argparse
import json
from pathlib import Path
import q32free27 as free
from q32free27 import OBS,POS,I,s,check,digest

HERE=Path(__file__).resolve().parent
Q=s.Q32
CACHE=OBS.fc.INPUTS[Q][2]
PINS={"q32free27.py":"96ae7530729903cf3de0df3ad75788c85f0bf55ffc78e61ba3f9122221e549e7",
      "q32native27.py":"d057a68b9c16357187b97ca940529c9289d08078e6446f52f122282223d2a482"}


def blocks(arm,prompt):
    layout=arm["layout"]
    cached=arm["rows"][I]["cached"]
    check(cached==CACHE==16128,"cache receipt")
    order=list(dict.fromkeys(r[0] for frame in layout for r in frame))
    check(len(order)==34 and prompt in order[2:],"sampler membership")
    measured=0
    cuts=[]
    end=cached
    for step,frame in enumerate(layout,1):
        measured+=int(frame[0][0] not in order[:2])
        hits=[j for j,r in enumerate(frame) if r[0]==prompt and r[1]<Q]
        if not hits:
            continue
        check(len(hits)==1,"duplicated slot")
        j=hits[0]
        _,start,q,draft=frame[j]
        p,c,d,g=OBS.geometry(frame,Q)
        offset=sum(r[2] for r in frame[:j])
        check(start==end and 0<q and start+q<=Q and not draft and
              offset+q<=c+g<=8064 and measured>0,"prefill boundary")
        end+=q
        cuts.append(dict(block=len(cuts)+1,start=start,end=end,q=q,step=step,
                         measured_step=measured,slot=j,width=len(frame),total=c+g,
                         prefill_requests=p,decode_requests=d,decode_rows=g,
                         begin_row=offset,end_row=offset+q,
                         flat=j+sum(r[3] for r in frame[:j]) if end==Q else None))
    check(cuts and end==Q and measured==len(arm["steps"]),"incomplete prefill")
    event=arm["events"][I][0]
    last=cuts[-1]
    check(event.role=="prefill" and (event.step,event.start,event.slot,event.offset,event.length,
          event.width,event.rows)==tuple(last[k] for k in ("step","start","slot","begin_row",
          "q","width","total")),"first emission")
    return dict(first_seen_measured_1based=order.index(prompt)-1,cached=cached,blocks=cuts)


def at(arm,records,j):
    event=arm["events"][I][j-1]
    row=records[j-1]
    frame=arm["layout"][event.step-1]
    _,start,q,n=frame[event.slot]
    bonus=int(event.role=="bonus")
    flat=event.slot+sum(r[3] for r in frame[:event.slot])+bonus
    check((row["position"],row["step"],row["flat"],row["offset"],row["role"],row["slot"])==
          (j,event.step,flat,event.offset,event.role,event.slot) and
          (start,q)==(event.start,event.length) and event.offset==sum(r[2] for r in frame[:event.slot])
          and event.rows==sum(r[2] for r in frame) and bonus<=n,"sample row")
    local=q-1 if event.role=="prefill" else bonus
    (a,x),(b,y)=row["top"]
    check(a!=b and x>=y and x-y==row["gap"],"raw scores")
    return dict(position=j,step=event.step,slot=event.slot,width=event.width,total=event.rows,
                role=event.role,absolute_input_position=start+local,
                physical_query_row=event.offset+local,compressed_score_row=flat,
                raw_top=x,raw_second=y,raw_gap=x-y,raw_tie=x==y,
                selected_in_raw_top2=(1 if row["choice"]==a else 2 if row["choice"]==b else None))


def geometry(arm,records,prompt):
    summary=blocks(arm,prompt)
    check(len(records)==512,"target coverage")
    summary.update(first_output=at(arm,records,1),output_280=at(arm,records,POS))
    last=summary["blocks"][-1]
    check(summary["first_output"]["physical_query_row"]==last["end_row"]-1 and
          summary["first_output"]["compressed_score_row"]==last["flat"],"last row")
    return summary


def intervals(a,b):
    # Intersect the actual spans; chunk indices can drift when the first cut differs.
    cuts=sorted({x[k] for x in a+b for k in ("start","end")})
    first_block=first_row=first_geometry=None
    for lo,hi in zip(cuts,cuts[1:]):
        x,y=(next(r for r in v if r["start"]<=lo<r["end"]) for v in (a,b))
        rows=[r["begin_row"]+lo-r["start"] for r in (x,y)]
        point=dict(logical_span=[lo,hi],blocks=[x["block"],y["block"]],rows_at_start=rows,
                   totals=[x["total"],y["total"]],steps=[x["step"],y["step"]])
        if first_block is None and (x["start"],x["end"])!=(y["start"],y["end"]):
            first_block=dict(point,first_cut=min(x["end"],y["end"]))
        if first_row is None and rows[0]!=rows[1]:
            first_row=point
        fields=[k for k in ("start","q","slot","width","begin_row","total","decode_rows",
                             "prefill_requests","decode_requests") if x[k]!=y[k]]
        if first_geometry is None and fields:
            first_geometry=dict(point,changed=fields)
    return dict(first_different_block=first_block,first_different_input_geometry=first_geometry,
                first_different_physical_row=first_row)


def compare(left,right,lg,rg):
    arm,x=left
    other,y=right
    check(arm["pid"]!=other["pid"] and arm["release"]!=other["release"] and
          arm["summary"]["sse_set_sha256"]!=other["summary"]["sse_set_sha256"] and
          [(r["request"],r["cached"]) for r in arm["rows"]]==
          [(r["request"],r["cached"]) for r in other["rows"]],"independent identical requests")
    result=intervals(lg["blocks"],rg["blocks"])
    ids=arm["rows"][I]["ids"]
    ids2=other["rows"][I]["ids"]
    diff=free.first(ids,ids2)
    limit=diff or 512
    def changed(key):
        return next((i+1 for i,(l,r) in enumerate(zip(x[:limit],y[:limit])) if l[key]!=r[key]),None)
    def score(i):
        l,r=x[i-1],y[i-1]
        a,b=[p[0] for p in l["top"]],[p[0] for p in r["top"]]
        return dict(position=i,same_output_prefix=ids[:i-1]==ids2[:i-1],same_draft=l["draft"]==r["draft"],
                    same_choice=l["choice"]==r["choice"],same_hidden=l["hidden"]==r["hidden"],
                    same_raw_logits=l["logits"]==r["logits"],same_raw_winner=a[0]==b[0],
                    top_two_reversed=a==b[::-1],opposite_choices=(
                        l["choice"]==a[0] and r["choice"]==b[0] and a==b[::-1] and
                        l["gap"]>0 and r["gap"]>0))
    result.update(first_id=diff,prior_or_current_only_through=limit,
                  first_observed={k:changed(k) for k in
                    ("hidden","logits","top","gap","draft","role","slot","offset","flat")},
                  first_output=score(1),output_280=score(POS),
                  full_layout_equal=arm["layout"]==other["layout"],causal_attribution=False)
    if diff is not None:
        result.update(first_conflict=score(diff),
                      conflict_rows=[at(arm,x,diff),at(other,y,diff)])
    return result


def reopen(helpers,owner,role):
    ctx=free.setup(helpers,role)
    if role=="Bobs":
        free.c.bind_prior(ctx,helpers.parent)
    check(owner.parent==ctx.scope and not (owner/role/"q38_wave").exists(),"not free service")
    report,arm,rows=free.inspect(ctx,owner,role)
    return ctx,(arm,rows),report


def audit(helpers,control,candidate,native=None):
    check(control!=candidate and native not in (control,candidate),"owner separation")
    check(digest(HERE/"q32free27.py")==PINS["q32free27.py"],"free observer drift")
    a,A,_=reopen(helpers,control,"Aobs")
    c,C,info=reopen(helpers,candidate,"Bobs")
    check(a.prompt==c.prompt and a.prompts==c.prompts and a.env_sha==c.env_sha and
          a.rendered["tw_observe.py"]==c.rendered["tw_observe.py"],"free binding")
    arms={"A":A,"C":C}
    if native:
        check(digest(HERE/"q32native27.py")==PINS["q32native27.py"],"ordered observer drift")
        import q32native27 as n
        ctx=n.configure(free.setup(helpers,"Aobs"),C[0]["layout"],C[0]["summary"],c.rendered)
        ob=n.inspect(ctx,native)
        check(ob["dispatched"]==ob["first"]==ctx.keys[2:],"ordered placement")
        records,_=free.read_trace(ctx,native,ob)
        arms["R"]=(ob,records)
    points={k:geometry(x,y,a.prompt) for k,(x,y) in arms.items()}
    comparisons={i+j:compare(arms[i],arms[j],points[i],points[j])
                 for i,j in (("A","C"),("A","R"),("C","R")) if j in arms}
    return dict(target="request-20",length=Q,outputs=512,bs=32,arms=points,comparisons=comparisons,
                C_coverage=info["coverage"]["prior_complete"],formal=False,causal_attribution=False,
                notes=["Steps, output positions, first appearances and block numbers are one-based.",
                       "Token offsets, slots, query rows and score rows are zero-based. Ends are exclusive.",
                       "Rows are unpadded scheduler query coordinates, not internal kernel permutations.",
                       "Only terminal hidden and pre-sampler logits were captured. Raw ties are unordered."])


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    for name in ("helpers","control","candidate","native"):
        cli.add_argument("--"+name,type=lambda s:Path(s).resolve(strict=True),required=name!="native")
    o=cli.parse_args()
    print(json.dumps(audit(o.helpers,o.control,o.candidate,o.native),sort_keys=True,allow_nan=False))
