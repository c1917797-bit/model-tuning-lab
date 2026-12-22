"""Step 824 evidence for logical, causal input equality at FIA layers 3 and 7.

Use render(observer_bytes), extract(ctx,owner,arm,rows), compare(left,right).
Reads happen after the original score. KV and mask hashing is deferred until
after the forward. This cannot certify immutable inputs during the kernel,
other slots, the workspace, or the causal source of any observed difference.
"""
import witness29 as base
from witness29 import HERE,d,w,check,digest,review

PIN="17eeed9443fa9b42a5fe8a014b18d71c0137971faa9466076602e79b975d2296"
LAYERS=(3,7)
N=33274

LIVE=r'''
def _version_kv29(x):
    try:
        return int(x._version)
    except RuntimeError as exc:
        if "version counter" not in str(exc).lower():
            raise
        return None


def _hold_kv29(t,kw,result,layer):
    pair=_sample29(t,kw,result,layer)
    if layer not in (3,7):
        return pair,None
    _check21(set(kw)==set(("query","key","value","num_key_value_heads","num_heads","scale",
                          "atten_mask","block_table","input_layout","block_size",
                          "actual_seq_lengths","actual_seq_lengths_kv","sparse_mode"))
             and kw["scale"]==0.0625,"KV29 score ABI")
    p=int(kw["block_size"])
    n=int(kw["actual_seq_lengths_kv"][11])
    k,v,m,b=(kw[name] for name in ("key","value","atten_mask","block_table"))
    _check21(n==33274 and p in (64,128,256,512) and k.shape==v.shape and len(k)>0
             and tuple(k.shape[1:]) in ((p,256),(p,1,256),(1,p,256))
             and k.dtype==v.dtype==t.bfloat16 and k.is_contiguous() and v.is_contiguous()
             and b.dtype in (t.int32,t.int64) and b.ndim==2 and len(b)>=13
             and b.shape[1]*p>=max(_KV29)
             and m.dtype in (t.bool,t.uint8,t.int8) and tuple(m.shape)==(2048,2048)
             and all(x.device==kw["query"].device for x in (k,v,m,b)),"KV29 paged ABI")
    # Keep one tiny index snapshot per sampled layer. K/V remain views of the
    # paged cache. Do not copy the full cache or launch any gather before O.
    table=b[11,:(n+p-1)//p]
    refs=(k.detach(),v.detach(),m.detach(),table.detach())
    versions=[_version_kv29(x) for x in refs]
    return pair,(p,n,refs,versions,table.detach().clone(),t.npu.current_stream())


def _logical_kv29(t,x,index,p,n):
    import numpy as np
    # One selected tensor at a time, max 16.5 MiB. Never read or hash a
    # different block because of an invalid id. Ignore the final page's tail.
    h=x.view(len(x),p,256).index_select(0,index).reshape(-1,256)[:n].cpu().contiguous()
    raw=h.view(t.int16).numpy().view(np.uint16)
    _check21(raw.shape==(n,256),"KV29 host shape")
    for start in range(0,n,2048):
        _check21(not np.any((raw[start:start+2048]&0x7f80)==0x7f80),"KV29 nonfinite")
    return dict(history=sha256(raw[:n-2]).hexdigest(),target=sha256(raw[n-2]).hexdigest(),
                draft=sha256(raw[n-1]).hexdigest())


def _describe_kv29(t,held):
    import numpy as np
    p,n,refs,before,index,stream=held
    k,v,mask,table=refs
    _check21(t.npu.current_stream()==stream,"KV29 stream changed")
    ids=index.cpu().tolist()
    _check21(len(ids)==len(set(ids))==(n+p-1)//p and min(ids)>=0
             and max(ids)<min(len(k),len(v)) and ids==table.cpu().tolist(),"KV29 active pages")
    # Validate host ids before issuing a bounded gather onto the original device.
    selected=index.to(dtype=t.int64)
    key=_logical_kv29(t,k,selected,p,n)
    value=_logical_kv29(t,v,selected,p,n)
    m=mask.cpu().contiguous().numpy()
    canonical=np.array_equal(m,np.triu(np.ones(m.shape,dtype=np.uint8),1))
    after=[_version_kv29(x) for x in refs]
    return dict(slot=11,rows=[22,23],tokens=n,history_tokens=n-2,block_size=p,
                active_pages=len(ids),active_last=n-(len(ids)-1)*p,page_map=digest(ids),
                same_stream=True,table_unchanged=True,scale=0.0625,
                mask=sha256(m).hexdigest(),mask_dtype=str(mask.dtype),triangular=bool(canonical),
                key=key,value=value,versions_before=before,versions_after=after)


def _finish_kv29(t,cell):
    pair,held=cell
    item=_audit29(t,pair)
    if held is not None:
        item["logical_kv"]=_describe_kv29(t,held)
    return item
'''


def render(obs):
    check(digest(HERE/"witness29.py")==PIN,"witness29 source")
    site=base.render(obs)
    body=w.free21.patch(site,w.sha(site),[
        ("cells.append(_sample29(t,kwargs,result,layer))",
         "cells.append(_hold_kv29(t,kwargs,result,layer))"),
        ("[_audit29(t,x) for x in cells]","[_finish_kv29(t,x) for x in cells]")])
    result=body+LIVE.encode()
    compile(result,"<tw_observe.kv29>","exec")
    return result


def _valid(x):
    p=x["block_size"]
    return (p in (64,128,256,512) and x["tokens"]==N and x["history_tokens"]==N-2
            and x["slot"]==11 and x["rows"]==[22,23] and x["active_pages"]==(N+p-1)//p
            and x["active_last"]==N-(x["active_pages"]-1)*p and x["scale"]==0.0625
            and x["same_stream"] is True and x["table_unchanged"] is True
            and x["mask_dtype"] in ("torch.bool","torch.int8","torch.uint8")
            and type(x["triangular"]) is bool and review.valid(x["mask"])
            and review.valid(x["page_map"]) and all(review.valid(x[k].get(part))
                for k in ("key","value") for part in ("history","target","draft"))
            and all(len(x[k])==4 and all(v is None or type(v) is int and v>=0 for v in x[k])
                    for k in ("versions_before","versions_after")))


def verify(report,tokens,positions):
    result=base.verify(report,tokens,positions)
    if not result["complete"]:
        return result
    cells=[x for x in report["score_calls"] if "logical_kv" in x]
    check([x["layer"] for x in cells]==list(LAYERS),"KV29 scope or missing evidence")
    for i,cell in enumerate(cells):
        data=cell["logical_kv"]
        check(_valid(data),"KV29 incomplete")
        result["layers"][i]["logical_kv"]=data
    return result


def extract(ctx,owner,arm,rows):
    result=d.private(base.extract,verify=verify)(ctx,owner,arm,rows)
    result.update(kv_layers=list(LAYERS),sample_window="post-score references, post-forward read",
                  kernel_entry_proven=False)
    return result


def _diff(a,b,swap=None):
    """Compare the whole pair or the visible causal prefix of one flat row."""
    x,y=a["logical_kv"],b["logical_kv"]
    check(_valid(x) and _valid(y) and a["layer"]==b["layer"] in LAYERS
          and all(base._pairs(item,("query","score")) for item in (a,b)),"KV29 pair")
    changes=[k for k in ("block_size","mask","mask_dtype","scale","triangular") if x[k]!=y[k]]
    if any(v["versions_before"]!=v["versions_after"] for v in (x,y)):
        changes.append("version_changed")
    # Only a verified upper-triangular mask and the fixed sparse_mode=3 can
    # exclude the second KV from row 22. Otherwise require both rows in full.
    causal=x["triangular"] and y["triangular"]
    pair=swap is None or not causal
    for j in ((0,1) if pair else (swap,)):
        if a["query"][j]!=b["query"][j]:
            changes.append("query"+str(j+22))
    for k in ("key","value"):
        for part in (("history","target") if causal and swap==0 else ("history","target","draft")):
            if x[k][part]!=y[k][part]:
                changes.append(k+"."+part)
    return changes


def compare(left,right):
    out=dict(comparable=False,layers=[],first_score_difference=None,
             causal_attribution=False,kernel_entry_proven=False,all_visible_inputs_equal=None,
             same_input_score_differences=[],all_other_slots_observed=False)
    if not all(x.get("kv_layers")==list(LAYERS) and x.get("complete")
               and x.get("geometry_match") for x in (left,right)):
        return out
    scan=base.compare(left,right)
    if not scan["comparable"]:
        return out
    out.update(comparable=True,first_observed_boundary=scan["first_observed_boundary"],
               first_by_row=scan["first_by_row"],all_visible_inputs_equal=True)
    for i,layer in enumerate(LAYERS):
        reports=[]
        for rank,(l,r) in enumerate(zip(left["ranks"],right["ranks"])):
            a,b=l["layers"][i],r["layers"][i]
            check(a["layer"]==b["layer"]==layer,"KV29 layer")
            x,y=a["logical_kv"],b["logical_kv"]
            changed=_diff(a,b)
            rows=[]
            for j in range(2):
                diff=_diff(a,b,j)
                same=a["score"][j]==b["score"][j]
                rows.append(dict(flat=22+j,comparable=not diff,input_differences=diff,
                                 score_equal=same if not diff else None))
                if not diff and not same:
                    event=dict(layer=layer,rank=rank,physical=rank+2,flat=22+j,
                               whole_pair_comparable=not changed)
                    out["same_input_score_differences"].append(event)
                    if out["first_score_difference"] is None:
                        out["first_score_difference"]=event
            reports.append(dict(rank=rank,physical=rank+2,pair_comparable=not changed,
                                input_differences=changed,page_map_equal=x["page_map"]==y["page_map"],
                                versions_readable=all(None not in v["versions_before"] for v in (x,y)),
                                causal_mask_verified=x["triangular"] and y["triangular"],rows=rows))
            if changed:
                out["all_visible_inputs_equal"]=False
        out["layers"].append(dict(layer=layer,ranks=reports,
                                  comparable=all(x["pair_comparable"] for x in reports)))
    return out
