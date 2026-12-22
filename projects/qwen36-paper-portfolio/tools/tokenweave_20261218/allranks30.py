"""Read-only step 824 pre/post score evidence for slot 11 on all four ranks.
No replay, model result replacement or communication between probes.
"""
import json
from pathlib import Path
import sys
import fullpages30 as full
from fullpages30 import check,digest,kv,w,pair,private,split,live,LAYERS

PIN="dafaee5e3c274f337f05d7dba5d23ae6a2af6f4bb508d90a4cf6145e4be70374"
MAPPING=[dict(rank=i,logical=i,physical=i+2) for i in range(4)]
WINDOW="all ranks pre/post score immediate"


def render(obs):
    check(digest(Path(full.__file__))==PIN,"unbound fullpages")
    site=full.render(obs)
    body=w.free21.patch(site,w.sha(site),[
        ("if t.distributed.get_rank()==3:","if t.distributed.get_rank() in range(4):"),
        ("    if t.distributed.get_rank()!=3:\n        return pair,None",
         '    _check21(t.distributed.get_rank() in range(4),"KV29 rank")'),
        ('    _check21(t.npu.current_device()==3 and physical(3)==5 and kw["query"].device.index==3,',
         '''    rank=t.distributed.get_rank()
    _check21(rank in range(4) and t.distributed.get_world_size()==4 and
             t.npu.current_device()==rank and physical(rank)==rank+2 and kw["query"].device.index==rank,''')])
    check(body.count(b"            result=op(*args,**kwargs)")==1,"score invocation")
    compile(body,"<tw_observe.allranks30>","exec")
    return body


def coverage(result):
    check(len(result["ranks"])==4,"rank count")
    items=[]
    for mapping,rec in zip(MAPPING,result["ranks"]):
        check(all(rec[k]==v for k,v in mapping.items()) and rec["kv_layers"]==list(LAYERS)
              and [x["layer"] for x in rec["layers"]]==list(LAYERS),"KV rank coverage")
        for x in rec["layers"]:
            data=x["logical_kv"]
            v=full.evidence(data)
            check(v==x["versions"] and data["query"]==x["query"],"KV evidence")
            items.append(v)
    check(len(items)==64,"incomplete layers")
    readable=not any(s["unreadable"] for s in items)
    stable=readable and not any(s["changed"] for s in items)
    same=all(s["bytes_equal"] for s in items)
    return dict(all_versions_readable=readable,versions_stable=stable,
                pre_post_bytes_equal=same,exact=stable and same and result["reductions_agree"] is True)


def extract(ctx,owner,arm,rows):
    result=private(kv.base.extract,verify=full.verify)(ctx,owner,arm,rows)
    result.update(kv_layers=list(LAYERS),sample_window=WINDOW,kernel_entry_proven=False,
                  mapping=MAPPING,timing_credit=False,all_versions_readable=False,
                  versions_stable=False,pre_post_bytes_equal=None,exact=False)
    if result["complete"]:
        root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
        for rank,rec in enumerate(result["ranks"]):
            path=root/f"sample-{rank}.jsonl"
            raw=path.read_bytes()
            check(w.sha(raw)==arm["summary"]["trace_sha256"][path.name],"trace drift")
            head=json.loads(raw.split(b"\n",1)[0])
            check(all(head[k]==v for k,v in MAPPING[rank].items())
                  and head["source"]==ctx.rendered["tw_observe.py"],"KV rank mapping")
            rec.update(MAPPING[rank])
        result.update(coverage(result))
    return result


def compare(left,right):
    scan=kv.base.compare(left,right)
    out=dict(comparable=False,ranks=[],first_by_row=scan["first_by_row"],
             first_observed_boundary=scan["first_observed_boundary"],causal_attribution=False,
             kernel_entry_proven=False,all_other_slots_observed=False)
    if not scan["comparable"]:
        return out
    for side in (left,right):
        check(side["kv_layers"]==list(LAYERS) and side["mapping"]==MAPPING
              and side["sample_window"]==WINDOW,"KV scope")
        check(all(side[k]==v for k,v in coverage(side).items()),"audit drift")
    diff=private(kv._diff,LAYERS=LAYERS)
    for rank,mapping in enumerate(MAPPING):
        items=[]
        for i,layer in enumerate(LAYERS):
            a,b=[s["ranks"][rank]["layers"][i] for s in (left,right)]
            x,y=a["logical_kv"],b["logical_kv"]
            versions=[a["versions"],b["versions"]]
            maps=x["page_map"]==y["page_map"] and x["table_bytes"]==y["table_bytes"]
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
            items.append(dict(mapping,layer=layer,versions=versions,page_map_equal=maps,
                              strides_equal=x["strides"]==y["strides"],rows=rows))
        out["ranks"].append(dict(mapping,layers=items))
    out["boundary_comparable"]=True
    out["comparable"]=all(r["comparable"] for rank in out["ranks"] for s in rank["layers"] for r in s["rows"])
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
