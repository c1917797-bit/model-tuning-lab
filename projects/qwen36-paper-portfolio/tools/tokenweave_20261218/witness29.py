"""Read-only step 824 diagnostic for the tw28-open order, never a timing run.

Wrap an existing trace26 observer via render(obs_bytes). After the original
arm, SSE, order and read_trace audits, call extract(ctx,owner,arm,rows) on
each side then compare(left,right). The input manifest here covers the
sampler history through 823 and the current frame/drafts. The caller still
binds the external order. No replay, no KV snapshots and no causal inference.
"""
import json
import repeat26 as r
from repeat26 import HERE,d,w,check,digest,review

STEP,OUTPUT,SLOT,ROW=824,506,11,22
STARTS=[33228,33232,33236,33242,33246,33250,33254,33260,33258,33260,33268,33272,33278]
LENGTHS=[2]*12+[1]
LAYERS=list(range(3,64,4))
STAGES=("query","score","input","local","after")
PINS={**d.PINS,**r.PINS}

# Capture only the two active rows of Q and the actual returned FIA buffer.
# Clone after the original call (Q is read-only); all transfers and hashing
# happen after the original forward. This is not a pre-call KV equality test.
_SCORE=r'''
_prior_fx26=_attach_fx26

def _pair29(t,x):
    h=x.cpu().contiguous()
    _check21(bool(t.isfinite(h).all()),"nonfinite boundary")
    return [_digest22(v.reshape(-1),t)["sha256"] for v in h]

def _sample29(t,kw,result,layer):
    _check21("out" not in kw and kw["num_heads"]==6 and kw["num_key_value_heads"]==1
             and kw["input_layout"]=="TND" and kw["sparse_mode"]==3
             and list(kw["actual_seq_lengths"])==list(range(2,25,2))+[25]
             and list(kw["actual_seq_lengths_kv"])==_KV29,"attention geometry")
    q,y=kw["query"],result[0]
    _check21(tuple(q.shape)==tuple(y.shape)==(25,6,256)
             and q.dtype==y.dtype==t.bfloat16,"attention ABI")
    return layer,q[22:24].detach().clone(),y[22:24].detach().clone()

def _audit29(t,cell):
    layer,q,y=cell
    return dict(layer=layer,query=_pair29(t,q),score=_pair29(t,y))

'''


def render(obs):
    """Preserve the supplied observer including its original register chain."""
    for k,h in PINS.items():
        check(digest(HERE/k)==h,"source drift "+k)
    patch=w.free21.patch
    site=patch(obs,w.sha(obs),[
        ("trace26=_commit26(point26,results))",
         "trace26=_commit26(point26,results),witness29=_take26(serial))")])
    body=patch(w.blob(HERE/"dispatch26_probe.py"),d.PINS["dispatch26_probe.py"],[
        ("if serial!=823:","if serial!=824:"),
        ('cells["serial"].cell_contents!=822','cells["serial"].cell_contents!=823'),
        ('active=(report["lengths"]==[2]*12+[1]',
         'active=(report["lengths"]==[2]*12+[1]\n'
         '                        and [int(b.num_computed_tokens_cpu[i]) for i in range(13)]==_STARTS29\n'
         '                        and cells["known"].cell_contents.get(b.req_ids[11])==_PROMPT26'),
        ("for i,layer in enumerate(layers):","for i,layer in enumerate(layers):\n            if i%4!=3: continue"),
        ('(("o",o,1536),("down",layer.mlp.down_proj,4352))','(("o",o,1536),)'),
        ("len(self.mapping)==128","len(self.mapping)==16"),
        ("return x[22].detach()","return x[22:24].detach()"),
        ('return _digest22(h,self.t)["sha256"]',
         'return [_digest22(v.reshape(-1),self.t)["sha256"] for v in h]')])
    helper=w.blob(HERE/"repeat26_probe.py")
    check(w.sha(helper)==r.PINS["repeat26_probe.py"],"attention probe drift")
    hook=helper[helper.index(b"def _attach_fx26("):]
    hook=patch(hook,w.sha(hook),[
        ("_fia_controls26(t,op,kwargs,result,layer)","_sample29(t,kwargs,result,layer)"),
        ("_fia_audit26(t,x)","_audit29(t,x)")])
    kv=[i+n for i,n in zip(STARTS,LENGTHS)]
    data=(f"\n_CONTEXT26={d.CONTEXT!r}\n_ACL26={d.ACL!r}\n"
          f"_ATTENTION26={r.ATTENTION!r}\n_DEVICE26={r.DEVICE!r}\n"
          f"_STARTS29={STARTS!r}\n_KV29={kv!r}\n")
    result=site+data.encode()+body+_SCORE.encode()+hook
    compile(result,"<tw_observe.witness29>","exec")
    return result


def _pairs(record,keys):
    return all(isinstance(record.get(k),list) and len(record[k])==2 and
               all(review.valid(v) for v in record[k]) for k in keys)


def verify(report,tokens,positions):
    # Reuse dispatch26's device check; the 128-projection check is deliberately
    # replaced by the exact ordered 16-attention-layer/two-row ABI below.
    info=d.verify(report,tokens,positions)
    if report is None:
        return dict(complete=False,device_bound=False,errors=info["errors"],layers=[])
    info.pop("projection_complete")
    f,p=report.get("score_calls",[]),report["projections"]
    complete=(info["device_bound"] and not info["errors"] and info["fx_functions"]>0
              and info["stream_capture"] is False and info["context"]["mode"]=="NONE"
              and not info["context"]["capturing"]
              and [x["layer"] for x in f]==[x["layer"] for x in p]==LAYERS
              and all(_pairs(x,STAGES[:2]) for x in f)
              and all(x["kind"]=="o" and x["height"]==info["padded"]
                      and _pairs(x,STAGES[2:]) for x in p))
    info.update(score_count=len(f),complete=bool(complete),
                layers=[dict(layer=i,**{k:(x if k in STAGES[:2] else y)[k] for k in STAGES})
                        for i,x,y in zip(LAYERS,f,p)] if complete else [])
    return info


def _hash(value):
    return w.sha(json.dumps(value,sort_keys=True,separators=(",",":")).encode())


def extract(ctx,owner,arm,rows):
    check(len(rows)==512 and len(ctx.prompts)==34 and d.OBS.fc.KEYS[22]=="request-20"
          and ctx.prompt==d.OBS.token_hash(ctx.prompts[22]),"request-20 binding")
    root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
    focus=rows[OUTPUT-1:OUTPUT+1]
    result=dict(step=STEP,slot=SLOT,output=OUTPUT,rows=[ROW,ROW+1],geometry_match=False,
                device_bound=False,complete=False,focus=focus,ranks=[],reductions_agree=None)
    for rank in range(4):
        path=root/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"sampler binding")
        frames=[json.loads(line) for line in raw.splitlines()[1:]]
        check(all((x["step"],x["rank"])==(i,rank) and (i==STEP or x["witness29"] is None)
                  for i,x in enumerate(frames,1)),"scope leakage")
        if len(frames)<STEP:
            return result
        frame=frames[STEP-1]
        if rank==0:
            geometry=frame["rows"]
            if ([x[1:] for x in geometry]!=[[a,n,n-1] for a,n in zip(STARTS,LENGTHS)]
                or geometry[SLOT][0]!=ctx.prompt or frame["trace26"]["previous"]!=505
                or any((x["position"],x["step"],x["slot"],x["flat"])!=(OUTPUT+i,STEP,SLOT,ROW+i)
                       for i,x in enumerate(focus))):
                return result
            prompts={d.OBS.token_hash(x):i for i,x in enumerate(ctx.prompts)}
            tokens,positions=d.device_expected(frame,prompts,arm["rows"])
            result.update(geometry_match=True,inputs_sha256=_hash([
                [(x["rows"],x["results"]) for x in frames[:STEP-1]],geometry,tokens,positions]))
        check(frame["rows"]==geometry,"rank geometry")
        result["ranks"].append(verify(frame["witness29"],tokens,positions))
    ranks=result["ranks"]
    result.update(device_bound=all(x["device_bound"] for x in ranks),
                  complete=all(x["complete"] for x in ranks))
    if result["complete"]:
        result["reductions_agree"]=all(len({tuple(x["layers"][i]["after"]) for x in ranks})==1
                                       for i in range(len(LAYERS)))
    return result


def compare(left,right):
    out=dict(comparable=False,first_observed_boundary=None,first_by_row=[None,None],
             differences=[],all_observed_equal=None,causal_attribution=False)
    if not (all(x["complete"] and x["device_bound"] and len(x["ranks"])==4
                and review.valid(x.get("inputs_sha256")) for x in (left,right))
            and left["inputs_sha256"]==right["inputs_sha256"]):
        return out
    a,b=left["ranks"],right["ranks"]
    out.update(comparable=True,reductions_agree=[left["reductions_agree"],right["reductions_agree"]],
               focus_equal=[{k:x[k]==y[k] for k in ("hidden","logits","choice")}
                            for x,y in zip(left["focus"],right["focus"])])
    for i,layer in enumerate(LAYERS):
        for stage in STAGES:
            for j in range(2):
                ranks=[k for k in range(4)
                       if a[k]["layers"][i][stage][j]!=b[k]["layers"][i][stage][j]]
                if ranks:
                    diff=dict(layer=layer,stage=stage,flat=ROW+j,ranks=ranks)
                    out["differences"].append(diff)
                    if out["first_by_row"][j] is None:
                        out["first_by_row"][j]=diff
    if out["differences"]:
        out["first_observed_boundary"]=out["differences"][0]
    out["all_observed_equal"]=(not out["differences"] and all(out["reductions_agree"])
                               and all(all(x.values()) for x in out["focus_equal"]))
    return out
