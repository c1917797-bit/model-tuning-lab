"""One genuine FIA per layer. Capture pre-score logical slot contents on
all ranks and preserve the original target pre/post gate. No timing credit.
"""
import json
from pathlib import Path
import sys
import allranks30 as prior
from allranks30 import check,digest,w,private,split,live,kv,pair,LAYERS

PIN="7200e2253a3b1d3b0f3ded0aee35e228f9b0b81ce7f4c1201a19bca2f233d3dc"
FIELDS=("query","key","value","atten_mask","block_table")
LENS=[s+n for s,n in zip(kv.base.STARTS,kv.base.LENGTHS)]
PARTS=("history","target","draft")

LIVE=r'''
def _binding31(t,kw):
    return [(id(x),x.data_ptr(),x.storage_offset(),tuple(x.shape),tuple(x.stride()),
             x.dtype,x.device) for x in (kw[k] for k in _FIELDS31)]


def _versions31(kw):
    return [_version_kv29(kw[k]) for k in _FIELDS31]


def _slothash31(t,x,ids,n,width):
    import numpy as np
    # One operand for one slot, at most 260*128*256*2 bytes. Preserve
    # non-dense page stride. No capacity flatten or physical page dump.
    a=x.view(len(x),128,256).index_select(0,ids).reshape(-1,256)[:n].cpu().contiguous()
    raw=a.view(t.int16).numpy().view(np.uint16)
    _check21(raw.shape==(n,256),"batch length")
    for start in range(0,n,2048):
        _check21(not np.any((raw[start:start+2048]&0x7f80)==0x7f80),"batch nonfinite")
    return dict(history=sha256(raw[:n-width]).hexdigest(),target=sha256(raw[n-width]).hexdigest(),
                draft=sha256(raw[-1]).hexdigest() if width==2 else None)


def _enter31(t,kw,layer):
    stream=t.npu.current_stream()
    signature=_binding31(t,kw)
    versions=_versions31(kw)
    target=_readfull30(t,kw,layer)
    q,k,v,m,b=(kw[name] for name in _FIELDS31)
    _check21(len(_KV29)==13 and all((n+127)//128==260 for n in _KV29),"batch pages")
    # Validate exactly the same host index bytes that drive the bounded gathers.
    table=b[:13,:260].detach().cpu().contiguous()
    queries=_pair29(t,q.detach())
    slots=[]
    for i,n in enumerate(_KV29):
        width=1 if i==12 else 2
        pages=table[i].tolist()
        _check21(len(pages)==len(set(pages))==260 and min(pages)>=0 and
                  max(pages)<min(len(k),len(v)),"batch table")
        sha=sha256(table[i].numpy()).hexdigest()
        if i==11:
            _check21(sha==target["table_bytes"] and queries[22:24]==target["query"],
                     "target changed")
            key,val=target["key"],target["value"]
        else:
            ids=table[i].to(device=q.device,dtype=t.int64)
            key=_slothash31(t,k,ids,n,width)
            val=_slothash31(t,v,ids,n,width)
        slots.append(dict(slot=i,first=2*i,width=width,n=n,key=key,value=val,
                          query=queries[2*i:2*i+width],table=sha))
    _check21(stream==t.npu.current_stream() and signature==_binding31(t,kw),"batch pre binding")
    target["batch31"]=dict(slots=slots,versions=[versions,_versions31(kw)],mask=target["mask"],
                           table_dtype=target["table_dtype"],mask_dtype=target["mask_dtype"])
    return target,stream,signature


def _exit31(t,kw,result,layer,entered):
    target,stream,signature=entered
    batch=target["batch31"]
    batch["versions"].append(_versions31(kw))
    _check21(stream==t.npu.current_stream() and signature==_binding31(t,kw),"batch post binding")
    cell=_hold_kv29(t,kw,result,layer,target)
    scores=_pair29(t,result[0].detach())
    for slot in batch["slots"]:
        i=slot["first"]
        slot["score"]=scores[i:i+slot["width"]]
    _check21(len(scores)==25 and stream==t.npu.current_stream() and signature==_binding31(t,kw),
             "batch exit binding")
    batch["versions"].append(_versions31(kw))
    batch.update(same_stream=True,operands_bound=True,score_calls=1,returned_original=True)
    return cell
'''


def render(obs):
    check(digest(Path(prior.__file__))==PIN,"unbound allranks")
    body=prior.render(obs)
    body=w.free21.patch(body,w.sha(body),[
        ("entered=_readfull30(t,kwargs,layer)","entered=_enter31(t,kwargs,layer)"),
        ("cells.append(_hold_kv29(t,kwargs,result,layer,entered))",
         "cells.append(_exit31(t,kwargs,result,layer,entered))")])
    check(body.count(b"            result=op(*args,**kwargs)")==1,"one score")
    body+=("\n_FIELDS31="+repr(FIELDS)+"\n").encode()+LIVE.encode()
    compile(body,"<tw_observe.batch31>","exec")
    return body


def validate(layer):
    pre=layer["logical_kv"]["pre"]
    b=pre["batch31"]
    check(b["same_stream"] is b["operands_bound"] is b["returned_original"] is True
          and type(b["score_calls"]) is int and b["score_calls"]==1
          and len(b["slots"])==13 and b["mask"]==pre["mask"]
          and b["mask_dtype"]==pre["mask_dtype"] and b["table_dtype"]==pre["table_dtype"],
          "batch coverage")
    for i,s in enumerate(b["slots"]):
        width=kv.base.LENGTHS[i]
        check((s["slot"],s["first"],s["width"],s["n"])==(i,2*i,width,LENS[i])
              and kv.review.valid(s["table"]) and all(len(s[f])==width and
              all(kv.review.valid(v) for v in s[f]) for f in ("query","score")),"slot geometry")
        for key in ("key","value"):
            check(set(s[key])==set(PARTS) and all(kv.review.valid(s[key][p]) for p in PARTS[:1+width])
                  and (width==2 or s[key]["draft"] is None),"KV digest")
    s=b["slots"][11]
    check(all(s[k]==pre[k] for k in ("key","value","query")) and s["table"]==pre["table_bytes"]
          and s["score"]==layer["score"],"target linkage")
    vs=b["versions"]
    check(len(vs)==4 and all(len(row)==5 and all(v is None or type(v) is int and v>=0 for v in row)
          for row in vs),"batch versions")
    return dict(unreadable=[k for k,col in zip(FIELDS,zip(*vs)) if None in col],
                changed=[k for k,col in zip(FIELDS,zip(*vs)) if len(set(col))!=1])


def extract(ctx,owner,arm,rows):
    report=prior.extract(ctx,owner,arm,rows)
    report.update(all_slot_pre_only=True,version_fields=FIELDS,batch_complete=False,
                  batch_checks=0,all_batch_versions_readable=False,batch_stable=False)
    if report["complete"]:
        items=[validate(c) for r in report["ranks"] for c in r["layers"]]
        check(len(items)==64,"batch layer count")
        readable=not any(i["unreadable"] for i in items)
        stable=readable and not any(i["changed"] for i in items)
        report.update(batch_complete=True,batch_checks=64,all_batch_versions_readable=readable,
                      batch_stable=stable,exact=report["exact"] and stable)
    return report


def slot_delta(a,b,slot):
    x,y=a["slots"][slot],b["slots"][slot]
    changes=[k for k in ("mask","mask_dtype") if a[k]!=b[k]]
    changes.extend("query."+str(x["first"]+j) for j in range(x["width"]) if x["query"][j]!=y["query"][j])
    changes.extend(k+"."+p for k in ("key","value") for p in PARTS if x[k][p]!=y[k][p])
    scores=[x["first"]+j for j in range(x["width"]) if x["score"][j]!=y["score"][j]]
    return dict(slot=slot,pre_differences=changes,matching_digests=not changes,
                table_equal=x["table"]==y["table"] and a["table_dtype"]==b["table_dtype"],
                score_digest_equal=not scores,score_changed_rows=scores)


def compare(left,right):
    out=prior.compare(left,right)
    out.update(first_content=None,first_table=None,first_score=None,all_slot_pre_only=True)
    if not out.get("boundary_comparable"):
        return out
    for side in (left,right):
        check(side["batch_complete"] and side["batch_checks"]==64,"incomplete batch")
    for i,layer in enumerate(LAYERS):
        for rank,rec in enumerate(out["ranks"]):
            cells=[s["ranks"][rank]["layers"][i] for s in (left,right)]
            flags=[validate(c) for c in cells]
            x,y=[c["logical_kv"]["pre"]["batch31"] for c in cells]
            item=rec["layers"][i]
            slots=[slot_delta(x,y,j) for j in range(13)]
            same=all(s["matching_digests"] and s["table_equal"] for s in slots)
            stable=not any(e["unreadable"] or e["changed"] for e in flags)
            item.update(slots=slots,batch_versions=flags,batch_inputs_match=same,
                        batch_comparable=same and stable)
            out["comparable"]=out["comparable"] and same and stable
            for row in slots:
                for name,k in (("content","matching_digests"),("table","table_equal"),
                               ("score","score_digest_equal")):
                    key="first_"+name
                    if out[key] is None and not row[k]:
                        out[key]=dict(row,rank=rank,physical=rank+2,layer=layer)
    return out


if __name__=="__main__":
    me=sys.modules[__name__]
    if sys.argv[1:2]==["compare"]:
        check(len(sys.argv)==4 and digest(Path(pair.__file__))==live.PAIR,"comparison source")
        res=private(pair.compare,w=me)(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:]))
        print(json.dumps(res,sort_keys=True,allow_nan=False))
        if not res["comparable"]:
            raise SystemExit(2)
    else:
        check(sys.argv[2:3] in (["A"],["P"]),"A/P only")
        private(split.main,audit=live.checked)(me)
