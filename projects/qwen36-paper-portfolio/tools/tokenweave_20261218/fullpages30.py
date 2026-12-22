"""Step 824, all 16 FIA layers on physical 5. No second score, no replay.
Hash the selected causal operands on each side of the actual call. Other
slots are not certified. Instrumentation may synchronize the current stream.
"""
import json
from pathlib import Path
import sys
import livepages30 as live
from livepages30 import check,digest,kv,w,pair,private,split

PIN="a07bbc2ecdb1c47d16576396b7f5e6284e4f83054b2958a648e09f07ae9b44b0"
LAYERS=tuple(kv.base.LAYERS)
WINDOW="pre/post score immediate"
BEFORE="""            entered=None
            if _thread26()==thread and not t.npu.is_current_stream_capturing():
                try:
                    if t.distributed.get_rank()==3:
                        _check21(not args and len(cells)<16 and self._layer_name==
                                 "language_model.model.layers.%d.self_attn.attn"%layer,"identity")
                        entered=_readfull30(t,kwargs,layer)
                except Exception as exc:
                    _error26(report,"pre_score",exc)
            result=op(*args,**kwargs)"""

READ=r'''
def _readfull30(t,kw,layer):
    q=kw["query"]
    _check21(tuple(q.shape)==(25,6,256) and q.dtype==t.bfloat16 and
             list(kw["actual_seq_lengths"])==list(range(2,25,2))+[25] and
             list(kw["actual_seq_lengths_kv"])==_KV29,"KV29 Q")
    version=_version_kv29(q)
    logical=_pagesfull30(t,kw,layer)
    mask=kw["atten_mask"]
    ids=kw["block_table"][11,:260]
    logical["table_dtype"]=str(ids.dtype)
    logical["table_bytes"]=sha256(ids.detach().cpu().contiguous().numpy()).hexdigest()
    logical["query"]=_pair29(t,q[22:24].detach())
    logical["q_versions"]=[version,_version_kv29(q)]
    return logical


def _hold_kv29(t,kw,result,layer,entered):
    pair=_sample29(t,kw,result,layer)
    if t.distributed.get_rank()!=3:
        return pair,None
    _check21(entered is not None,"KV29 missing pre")
    post=_readfull30(t,kw,layer)
    post["pre"]=entered
    return pair,post
'''


def render(obs):
    check(digest(Path(live.__file__))==PIN,"unbound livepages")
    site=live.render(obs)
    begin=site.index(b"def _hold_kv29(")
    end=site.index(b"    _check21(set(kw)==set(",begin)
    site=site[:begin]+b"def _pagesfull30(t,kw,layer):\n"+site[end:]
    body=w.free21.patch(site,w.sha(site),[
        ("            result=op(*args,**kwargs)",BEFORE),
        ("cells.append(_hold_kv29(t,kwargs,result,layer))",
         "cells.append(_hold_kv29(t,kwargs,result,layer,entered))"),
        ("return pair,_describe_kv29(t,","return _describe_kv29(t,"),
        ("if layer in (3,7,43):","if layer in range(3,64,4):"),
        ("Do not copy the full cache or launch any gather before O.",
         "Only hash bounded logical slices, before and after the score.")])+READ.encode()
    compile(body,"<tw_observe.fullpages30>","exec")
    return body


def evidence(post):
    pre=post["pre"]
    unreadable=set()
    changed=set()
    for data in (pre,post):
        obs=live.flags(data)
        unreadable.update(obs["unreadable"])
        changed.update(obs["changed"])
        check(kv.base._pairs(data,["query"]) and kv.review.valid(data["table_bytes"])
              and data["table_dtype"] in ("torch.int32","torch.int64")
              and len(data["q_versions"])==2 and all(v is None or type(v) is int and v>=0
              for v in data["q_versions"]),"fullpages query or table")
        if None in data["q_versions"]:
            unreadable.add("query")
    for field,a,b in zip(live.FIELDS,pre["versions_after"],post["versions_before"]):
        if a!=b:
            changed.add(field)
    if len(set(pre["q_versions"]+post["q_versions"]))!=1:
        changed.add("query")
    keys=("query","key","value","mask","mask_dtype","table_bytes","table_dtype","page_map","strides")
    diff=[k for k in keys if pre[k]!=post[k]]
    return dict(unreadable=sorted(unreadable),changed=sorted(changed),byte_differences=diff,
                bytes_equal=not diff,stable=not unreadable and not changed and not diff)


def verify(report,tokens,positions):
    result=private(live.verify,LAYERS=LAYERS)(report,tokens,positions)
    for x in result["layers"]:
        if "logical_kv" in x:
            check(x["logical_kv"]["query"]==x["query"],"post Q changed")
            x["versions"]=evidence(x["logical_kv"])
    return result


def extract(ctx,owner,arm,rows):
    result=private(kv.base.extract,verify=verify)(ctx,owner,arm,rows)
    result.update(kv_layers=list(LAYERS),sample_window=WINDOW,kernel_entry_proven=False,
                  physical=5,logical=3,timing_credit=False,all_versions_readable=False,
                  versions_stable=False,pre_post_bytes_equal=None,exact=False)
    if result["complete"]:
        root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
        for rank,rec in enumerate(result["ranks"]):
            path=root/f"sample-{rank}.jsonl"
            raw=path.read_bytes()
            check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"trace drift")
            head=json.loads(raw.split(b"\n",1)[0])
            check(head["rank"]==head["logical"]==rank and head["physical"]==rank+2
                  and head["source"]==ctx.rendered["tw_observe.py"]
                  and rec["kv_layers"]==(list(LAYERS) if rank==3 else []),"KV rank coverage")
        v=[x["versions"] for x in result["ranks"][3]["layers"]]
        check(len(v)==16,"fullpages coverage")
        readable=not any(x["unreadable"] for x in v)
        stable=readable and not any(x["changed"] for x in v)
        same=all(x["bytes_equal"] for x in v)
        result.update(all_versions_readable=readable,versions_stable=stable,
                      pre_post_bytes_equal=same,exact=stable and same and result["reductions_agree"] is True)
    return result


def compare(left,right):
    scan=kv.base.compare(left,right)
    out=dict(comparable=False,layers=[],first_by_row=scan["first_by_row"],
             first_observed_boundary=scan["first_observed_boundary"],causal_attribution=False,
             kernel_entry_proven=False,all_other_slots_observed=False)
    if not scan["comparable"]:
        return out
    for side in (left,right):
        check(side["kv_layers"]==list(LAYERS) and side["physical"]==5 and side["logical"]==3
              and side["sample_window"]==WINDOW,"KV scope")
    diff=private(kv._diff,LAYERS=LAYERS)
    for i,layer in enumerate(LAYERS):
        a,b=[s["ranks"][3]["layers"][i] for s in (left,right)]
        check(a["layer"]==b["layer"]==layer,"KV layer")
        x,y=a["logical_kv"],b["logical_kv"]
        versions=[evidence(z) for z in (x,y)]
        maps=x["page_map"]==y["page_map"] and x["table_bytes"]==y["table_bytes"]
        strides=x["strides"]==y["strides"]
        rows=[]
        for j in range(2):
            changes=[]
            for pre in (True,False):
                aa,bb=[dict(v,logical_kv=z["pre"],query=z["pre"]["query"]) if pre else v
                       for v,z in ((a,x),(b,y))]
                delta=diff(aa,bb,j)
                delta.extend(k for k in ("table_dtype","table_bytes","page_map","strides")
                             if aa["logical_kv"][k]!=bb["logical_kv"][k])
                changes.append(delta)
            same=not any(changes) and all(v["bytes_equal"] for v in versions)
            rows.append(dict(flat=22+j,input_differences=changes[1],pre_differences=changes[0],
                             matching_digests=same,comparable=same and all(v["stable"] for v in versions),
                             score_digest_equal=a["score"][j]==b["score"][j]))
        out["layers"].append(dict(layer=layer,physical=5,versions=versions,page_map_equal=maps,
                                  strides_equal=strides,rows=rows))
    out["boundary_comparable"]=True
    out["comparable"]=all(r["comparable"] for s in out["layers"] for r in s["rows"])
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
        private(split.main,audit=live.checked)(me)
