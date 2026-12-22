"""Step 824 only. Native FIA-v1 repeats on the same live read-only operands.

Measure bit discrepancies only. Keep the first default return object. Refuse
a partial probe even if the primary stream matches both ordered references.
"""
import sys
from pathlib import Path
import interleave30 as first
import split29 as split
from split29 import check,digest

PIN="43de185b46709c80cb23b386e1b64efb7482bc4746739cee8900b536f924eb6f"
NAMES=["native","D1","D2","Z1","Z2"]
# 212.25 MiB observed with this score ABI. Allow 224, 24 for allocator
# rounding and sparse counters, and retain at least 160 MiB of headroom.
REQUIRED=(224+24+160)*first.MIB

LIVE=r'''
def _identity30(kw):
    return [(id(x),x.data_ptr(),x.storage_offset(),tuple(x.shape),tuple(x.stride()),
             str(x.device),str(x.dtype)) for x in (kw[k] for k in _FIELDS30)]


def _repeat30(t,tn,kw,result,entry):
    q,k,v,b,m=(kw[x] for x in _FIELDS30)
    y=result[0]
    _ensure30(set(kw)==set(("query","key","value","num_key_value_heads","num_heads","scale",
                          "atten_mask","block_table","input_layout","block_size",
                          "actual_seq_lengths","actual_seq_lengths_kv","sparse_mode"))
              and (kw["input_layout"],kw["sparse_mode"],kw["num_heads"],kw["num_key_value_heads"],
                   kw["block_size"],kw["scale"])==("TND",3,6,1,128,0.0625)
              and list(kw["actual_seq_lengths"])==_QLENS29 and list(kw["actual_seq_lengths_kv"])==_KV30
              and tuple(q.shape)==tuple(y.shape)==(25,6,256)
              and q.dtype==k.dtype==v.dtype==y.dtype==t.bfloat16 and k.shape==v.shape
              and tuple(k.shape[1:]) in ((128,256),(1,128,256),(128,1,256))
              and b.ndim==2 and len(b)>=13 and 260<=b.shape[1]<=8192
              and b.dtype in (t.int32,t.int64) and tuple(m.shape)==(2048,2048)
              and m.dtype in (t.int8,t.uint8,t.bool) and all(x.device==q.device for x in (k,v,b,m,y)),
              "geometry")
    stream=t.npu.current_stream()
    ident=_identity30(kw)
    scores=[y.detach().clone()]
    live=[q,k,v,b,m]+[z for z in result if t.is_tensor(z)]
    for name in _NAMES30[1:]:
        private=name.startswith("Z")
        if private:
            receipt=dict(name=name)
            entry["budgets"].append(receipt)
            try:
                _budget30(t,tn,receipt)
            except Exception as exc:
                entry["error"]=str(exc) if str(exc).startswith("interleave30 ") else type(exc).__name__
                break
        _ensure30(_identity30(kw)==ident and t.npu.current_stream()==stream and
                  list(kw["actual_seq_lengths"])==_QLENS29 and list(kw["actual_seq_lengths_kv"])==_KV30,
                  "input binding changed")
        entry["live_versions"].append(_versions30(kw))
        if private:
            out,amount=_one30(t,tn,kw,live+scores,stream)
            entry["workspace"].append(amount)
        else:
            out=tn.npu_fused_infer_attention_score(**kw)[0]
        entry["live_versions"].append(_versions30(kw))
        _ensure30(_identity30(kw)==ident and out.shape==q.shape and out.dtype==q.dtype
                  and out.device==q.device and t.npu.current_stream()==stream and
                  out.data_ptr() not in [x.data_ptr() for x in live+scores],"unexpected output")
        entry["order"].append(name)
        scores.append(out)
        if name in ("D2","Z1","Z2"):
            # Finish each private launch before checking the next budget.
            # Only integer counts are read out, never any score or operand.
            _ensure30(all(bool(t.isfinite(x).all().item()) for x in scores)
                      and _delta30(t,y,scores[0])["total"]==0,"native return changed or nonfinite")
            for j in range(len(scores)):
                for i in range(j):
                    key=_NAMES30[i]+"_"+_NAMES30[j]
                    if key not in entry["diffs"]:
                        entry["diffs"][key]=_delta30(t,scores[i],scores[j])
            entry["native_preserved"]=True
    entry["complete"]=entry["order"]==_NAMES30 and "error" not in entry


def _out_ws29(t,tn,kw,layer,record):
    before=_versions30(kw)
    result=tn.npu_fused_infer_attention_score(**kw)
    entry=dict(layer=layer,complete=False,order=["native"],budgets=[],workspace=[],
               diffs={},live_versions=[before,_versions30(kw)])
    record["calls"].append(entry)
    try:
        _repeat30(t,tn,kw,result,entry)
    except Exception as exc:
        entry.update(complete=False,error=str(exc) if str(exc).startswith("interleave30 ")
                     else type(exc).__name__)
    entry["live_versions"].append(_versions30(kw))
    return result
'''


def render(obs):
    check(digest(Path(first.__file__))==PIN,"interleave30 source changed")
    body=first.render(obs)
    # Retain exactly its source, sampler, rank and model guards. Omit the
    # compact table, gather and layout conversion implementation entirely.
    body=body[:body.index(b"def _mapping30(")]+body[body.index(b"def _delta30("):]
    body=body[:body.index(b"def _shadow30(")]+LIVE.encode()+b"\n"+body[body.index(b"def _bind_ws29("):]
    for old,new in ((f"_NAMES30={first.NAMES!r}",f"_NAMES30={NAMES!r}"),
                    (f"_REQUIRED30={first.REQUIRED}",f"_REQUIRED30={REQUIRED}"),
                    ("0<size<=256*1024**2","0<size<=224*1024**2"),
                    ("per=counts.sum(dim=-1,dtype=t.int32).cpu().tolist()",
                     "per=counts.sum(dim=-1,dtype=t.int32).tolist()")):
        check(body.count(old.encode())==1,"bounded30 anchor")
        body=body.replace(old.encode(),new.encode())
    compile(body,"<tw_observe.bounded30>","exec")
    return body


def version_summary(entry):
    samples=entry["live_versions"]
    check(len(samples)==2*len(entry["order"])+1 and
          all(set(v)==set(first.FIELDS) and all(j is None or type(j) is int and j>=0
              for j in v.values()) for v in samples),"counter coverage")
    changes=[[k for k in first.FIELDS if a[k]!=b[k]] for a,b in zip(samples,samples[1:])]
    return dict(changed=any(changes),live_changes=changes,
                all_readable=all(None not in v.values() for v in samples))


def validate_entry(entry):
    order=entry["order"]
    check(order==NAMES[:len(order)] and 1<=len(order)<=5,"bounded call order")
    done=entry["complete"]
    if not done:
        check(done is False and entry.get("error"),"missing rejection")
        if len(order)<3 or not entry.get("native_preserved") or len(entry["live_versions"])!=2*len(order)+1:
            return False
    else:
        check(done is True and "error" not in entry and order==NAMES,"incomplete calls")
    check(entry["native_preserved"] is True,"lost native output")
    version_summary(entry)
    count=len(order)-3
    check(len(entry["workspace"])==count and len(entry["budgets"])>=count
          and all(type(v) is int and 0<v<=224*first.MIB for v in entry["workspace"]),
          "unexpected scratch")
    for idx,mem in enumerate(entry["budgets"][:count]):
        check(mem["name"]==NAMES[idx+3] and mem["required"]==REQUIRED
              and mem["total_memory"]>=mem["reserved"]>=mem["allocated"]>=0
              and mem["active"]>=mem["allocated"] and mem["cached"]==mem["reserved"]-mem["active"]
              and 0<=mem["whole"]<=mem["cached"] and mem["free"]+mem["whole"]>=REQUIRED
              and (mem["inactive_split"] is None or
                   mem["whole"]<=max(0,mem["cached"]-mem["inactive_split"])), "private memory")
    check(set(entry["diffs"])=={a+"_"+b for i,a in enumerate(order) for b in order[i+1:]},
          "comparison coverage")
    for d in entry["diffs"].values():
        per=d["per_head"]
        check(len(per)==25 and all(len(row)==6 and all(type(z) is int and 0<=z<=256 for z in row)
              for row in per) and d["total"]==sum(map(sum,per))
              and d["row22"]==sum(per[22]) and d["row23"]==sum(per[23]),"mismatch count")
    return done


def extract(ctx,owner,arm,rows):
    report=split.private(first.extract,NAMES=NAMES,validate_entry=validate_entry,
                         version_summary=version_summary)(ctx,owner,arm,rows)
    for entry in report["calls"]:
        if len(entry["live_versions"])==2*len(entry["order"])+1:
            entry["versions"]=version_summary(entry)
        entry["version_order"]=[name+suffix for name in entry["order"]
                                for suffix in ("_before","_after")]+["layer_exit"]
    report.pop("live_version_order")
    report.update(layout_changed=False,default_only=all(len(c["order"])==3 for c in report["calls"]),
                  output_exact=report["complete"] and all(d["total"]==0 for c in report["calls"]
                                                         for d in c["diffs"].values()))
    report["exact"]=report["exact"] and report["all_versions_readable"]
    return report


if __name__=="__main__":
    split.private(split.main,audit=first.checked)(sys.modules[__name__])
