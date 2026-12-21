"""Trace26 plus a single forward boundary at global step 823.

Same CLI and controls as trace26.py. If unavailable, inner graph data are
unknown, never inferred from batch width, force_eager or prior observations.
"""
import json
from pathlib import Path
import trace26 as t
from trace26 import OBS,HERE,check,digest,private,s,w,review

STEP,OUTPUT,SLOT,ROW=823,479,11,22
CONTEXT="cc1473477dcc7b762c3901b25cc7bf35c06a2c42f193136fed553abf6fe33f0e"
ACL="8e1c269e331d005f1361acc5cec24402bff7ae39b75e952ea890da7812804955"
PINS={"trace26.py":"02a8482c12a14f36e3bce26fd95580d9bd3807d9ab529d77cd202189b6a4cd92",
      "dispatch26_probe.py":"a28308dd4a9072f6c66f7ee15e8ea88cf432a94f87ada0c3029df95d13a2b2fb"}


def render(prompt):
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"dispatch source drift "+k)
    before=t.render(prompt)
    body=w.free21.patch(before,w.sha(before),[
        ("trace26=_commit26(point26,results))",
         "trace26=_commit26(point26,results),dispatch26=_take26(serial))")])
    body+=f"\n_CONTEXT26={CONTEXT!r}\n_ACL26={ACL!r}\n".encode()
    body+=w.blob(HERE/"dispatch26_probe.py")
    compile(body,"<tw_observe.dispatch26>","exec")
    return body


def setup(helpers,workspace):
    a,control,p=private(t.setup,render=render)(helpers,workspace)
    for ctx in (a,p):
        ctx.binding.update(dispatch_step=STEP,dispatch_sources=PINS,context=CONTEXT,acl=ACL)
    return a,control,p


expected=private(t.expected,__file__=__file__)


def geometry(frame,prompt):
    r=frame["rows"]
    return (len(r)==13 and [q for _,_,q,_ in r]==[2]*12+[1] and
            [n for _,_,_,n in r]==[1]*12+[0] and all(x[1]>=s.Q32 for x in r)
            and r[SLOT][0]==prompt and r[SLOT][1]==33245 and r[-1][1]==33278)


def device_expected(frame,prompts,rows):
    """Previous real SSE ID and actual proposed draft, not the sampled replacement."""
    inputs=[]
    positions=[]
    for (key,start,q,count),out in zip(frame["rows"],frame["results"]):
        i=prompts[key]
        check(q==1+count and 0<=start-s.Q32<512,"decode input index")
        inputs.append(OBS.token_hash([rows[i]["ids"][start-s.Q32]]))
        if count:
            check(review.valid(out[4]),"draft unavailable")
            inputs.append(out[4])
        positions.extend(OBS.token_hash([pos]) for pos in range(start,start+q))
    check(len(inputs)==len(positions)==25,"input height")
    return inputs,positions


def verify(report,inputs,positions):
    if report is None:
        return dict(observed=False,device_bound=False,projection_complete=False,
                    errors=["forward_unobserved"])
    context=report["context"]
    device=report["device"]
    known=context is not None and context["mode"] is not None
    ids=pos=False
    if device is not None:
        ids=device["tokens"]==inputs
        pos=device["positions"] in ([positions],[positions]*3)
    padded=report.get("padded")
    geom=(report.get("lengths")==[2]*12+[1] and report.get("width")==13
          and type(padded) is int and padded>=25)
    desc=context.get("descriptor") if known else None
    if desc is not None:
        geom=geom and desc["num_tokens"]==padded
    if device is not None:
        geom=geom and report["input_shape"]==[padded] and report["position_shape"] in (
            [padded],[3,padded])
    records=report["projections"]
    order=[(i,k) for i in range(64) for k in ("o","down")]
    complete=(known and context["mode"]=="NONE" and not report["errors"]
              and report["fx_functions"]>0 and [(r["layer"],r["kind"]) for r in records]==order
              and all(r["height"]==padded and all(review.valid(r[k]) for k in (
                  "input","local","after")) for r in records))
    return dict(observed=known,context=context,wrapper=report["wrapper"],
                replay_proven=False,stream_capture=report.get("stream_capture"),
                padded=padded,input_shape=report.get("input_shape"),
                position_shape=report.get("position_shape"),uses_mrope=report.get("uses_mrope"),
                device_read=device is not None,device_ids_match=ids,device_positions_match=pos,
                observed_geometry_match=geom,device_bound=bool(known and ids and pos and geom),
                fx_functions=report["fx_functions"],projection_count=len(records),
                projection_complete=complete,errors=report["errors"])


def extract(ctx,owner,arm,rows):
    root=owner/("Aobs" if ctx.arm=="A" else "Bobs")
    ranks=[]
    projections=[]
    frame=None
    for rank in range(4):
        path=root/"q38_observe"/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"sampler binding")
        records=[json.loads(line) for line in raw.splitlines()[1:]]
        check(all(r["dispatch26"] is None for r in records if r["step"]!=STEP),"scope leakage")
        event=records[STEP-1] if len(records)>=STEP else None
        if not rank:
            frame=event
            if frame is None or not geometry(frame,ctx.prompt):
                return dict(geometry_match=False,device_bound=False,projection_complete=False),[]
            prompts={OBS.token_hash(x):i for i,x in enumerate(ctx.prompts)}
            tokens,positions=device_expected(frame,prompts,arm["rows"])
        check(event["rows"]==frame["rows"] and event["rank"]==rank and event["step"]==STEP,
              "rank geometry")
        report=event["dispatch26"]
        ranks.append(verify(report,tokens,positions))
        projections.append(report["projections"] if report else [])
    focus=rows[OUTPUT-1]
    check((focus["step"],focus["slot"],focus["flat"])==(STEP,SLOT,ROW),"selection")
    complete=all(r["projection_complete"] for r in ranks)
    reduced=None
    if complete:
        reduced=all(len({items[i]["after"] for items in projections})==1 for i in range(128))
    return dict(geometry_match=True,step=STEP,output=OUTPUT,slot=SLOT,row=ROW,focus=focus,
                ranks=ranks,device_bound=all(r["device_bound"] for r in ranks),
                projection_complete=complete,reductions_agree_across_ranks=reduced,
                internal_graph_replay_proven=False),projections


def compare(left,right,scan):
    a,x=left
    b,y=right
    aligned=(scan["comparable_rows"]>=OUTPUT and a["device_bound"] and b["device_bound"])
    observed=bool(aligned and a["projection_complete"] and b["projection_complete"])
    out=dict(device_context_matched=aligned,projection_comparable=observed,
             original_first_drift_reproduced=bool(aligned and all(
                 scan["prefix"][k]["first"]==OUTPUT for k in ("hidden","logits"))),
             first_observed_boundary=None,causal_attribution=False)
    if aligned:
        out["same_dispatch"]=[all(m[k]==n[k] for k in ("context","wrapper","padded",
                              "input_shape","position_shape")) for m,n in zip(a["ranks"],b["ranks"])]
    if not observed:
        return out
    changes=[]
    for i in range(128):
        for stage in ("input","local","after"):
            ranks=[r for r in range(4) if x[r][i][stage]!=y[r][i][stage]]
            if ranks:
                changes.append(dict(layer=x[0][i]["layer"],kind=x[0][i]["kind"],stage=stage,ranks=ranks))
    out.update(first_observed_boundary=changes[0] if changes else None,changed_boundaries=len(changes))
    return out


def audit(opt,a,control,p):
    results={}
    def traced(ctx,owner,arm):
        rows,summary=t.trace(ctx,owner,arm)
        results[ctx.arm]=extract(ctx,owner,arm,rows)
        return rows,summary
    doc=private(t.audit,expected=expected,trace=traced)(opt,a,control,p)
    doc["dispatch"]={k:value[0] for k,value in results.items()}
    if opt.parent_owner:
        doc["dispatch_pair"]=compare(results["A"],results["P"],doc["scan"])
    doc["dispatch_binding_passed"]=all(point["device_bound"] for point in doc["dispatch"].values())
    doc["original_replay_exact"]=doc["replay_exact"]
    doc["replay_exact"]=doc["original_replay_exact"] and doc["dispatch_binding_passed"]
    return doc


if __name__=="__main__":
    private(t.main,__file__=__file__,setup=setup,expected=expected,audit=audit)()
