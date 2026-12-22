"""Step 824, rank 3. Hash logical KV immediately after the real score.
Use plan/run/audit as in split29, then compare native.json candidate.json.
Post-score observations never certify kernel entry or the other twelve slots.
"""
import json
from pathlib import Path
import sys
import split29 as split
import stride29 as stride
import stridepair29 as pair
from split29 import check, digest, private
from stride29 import kv, w

LAYERS = (3, 7, 43)
PIN = "8accfd51a1711cbbced396401f7d695d1e18c60d0e7891dee9eddbdfe947714f"
PAIR = "32cc75b342faea9d69b5c2707ea3df5ef5370e1e67c4b20483bbd93072313684"
FIELDS = ("key", "value", "mask", "table")

# Only one bounded logical run is gathered at a time. BF16 is transferred
# locally as bytes and never written to a file or included in a receipt.
BLOCKS = r'''
def _logical_kv29(t,x,index,p,n):
    import numpy as np
    flat=x.view(len(x),p,256)
    sums=[sha256() for _ in range(3)]
    rows=0
    for i in range(0,len(index),16):
        ids=index[i:i+16]
        count=min(len(ids)*p,n-rows)
        _check21(count>0,"KV29 chunk bounds")
        h=flat.index_select(0,ids).reshape(-1,256)[:count].cpu().contiguous()
        raw=h.view(t.int16).numpy().view(np.uint16)
        _check21(raw.shape==(count,256) and not np.any((raw&0x7f80)==0x7f80),"KV29 invalid chunk")
        for j,(lo,hi) in enumerate(((0,n-2),(n-2,n-1),(n-1,n))):
            a,b=max(rows,lo),min(rows+count,hi)
            if a<b:
                sums[j].update(raw[a-rows:b-rows])
        rows+=count
    _check21(rows==n,"KV29 missing logical row")
    return dict(zip(("history","target","draft"),[s.hexdigest() for s in sums]))


'''


def render(obs):
    check(digest(Path(stride.__file__))==PIN,"stride source")
    site=stride.render(obs)
    site=site[:site.index(b"def _logical_kv29(")]+BLOCKS.encode()+site[site.index(b"def _describe_kv29("):]
    body=w.free21.patch(site,w.sha(site),[
        ("if layer not in (3,7):", """if layer not in (3,7,43) or t.distributed.get_rank()!=3:"""),
        ("    p=int(kw[\"block_size\"])", """    from tw_capture import physical
    _check21(t.npu.current_device()==3 and physical(3)==5 and kw["query"].device.index==3,
             "KV29 device")
    p=int(kw["block_size"])
    _check21(p==128,"KV29 page")"""),
        ("return pair,(p,n,refs,versions,table.detach().clone(),t.npu.current_stream())",
         "return pair,_describe_kv29(t,(p,n,refs,versions,table.detach().clone(),t.npu.current_stream()))"),
        ('item["logical_kv"]=_describe_kv29(t,held)','item["logical_kv"]=held'),
        ("if layer in (3,7):","if layer in (3,7,43):")])
    compile(body,"<tw_observe.livepages30>","exec")
    return body


def flags(data):
    check(kv._valid(data) and data["block_size"]==128 and
          all(len(x)==3 and x[0]>=128*256 and x[1:]==[256,1] for x in data["strides"])
          and len(data["strides"])==2,"invalid live pages")
    pairs=list(zip(data["versions_before"],data["versions_after"]))
    return dict(unreadable=[k for k,(a,b) in zip(FIELDS,pairs) if a is None or b is None],
                changed=[k for k,(a,b) in zip(FIELDS,pairs) if a!=b])


def verify(report,tokens,positions):
    result=kv.base.verify(report,tokens,positions)
    if result["complete"]:
        cells=[c for c in report["score_calls"] if "logical_kv" in c]
        observed=[c["layer"] for c in cells]
        check(not cells or observed==list(LAYERS),"partial live pages")
        index={v["layer"]:v for v in result["layers"]}
        for c in cells:
            target=index[c["layer"]]
            target["versions"]=flags(c["logical_kv"])
            target["logical_kv"]=c["logical_kv"]
        result["kv_layers"]=observed
    return result


def extract(ctx,owner,arm,rows):
    result=private(kv.base.extract,verify=verify)(ctx,owner,arm,rows)
    result.update(kv_layers=list(LAYERS),sample_window="post-score immediate",
                  kernel_entry_proven=False,physical=5,logical=3,timing_credit=False,
                  all_versions_readable=False,versions_stable=False,exact=False)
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
        v=[x["versions"] for x in result["ranks"][3]["layers"] if "versions" in x]
        readable=len(v)==3 and not any(x["unreadable"] for x in v)
        stable=readable and not any(x["changed"] for x in v)
        result.update(all_versions_readable=readable,versions_stable=stable,
                      exact=stable and result["reductions_agree"] is True)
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
              and side["sample_window"]=="post-score immediate","KV scope")
    diff=private(kv._diff,LAYERS=LAYERS)
    for layer in LAYERS:
        a,b=[next(x for x in s["ranks"][3]["layers"] if x["layer"]==layer)
             for s in (left,right)]
        x,y=a["logical_kv"],b["logical_kv"]
        versions=[flags(z) for z in (x,y)]
        maps=x["page_map"]==y["page_map"]
        strides=x["strides"]==y["strides"]
        rows=[]
        for j in range(2):
            changed=diff(a,b,j)
            trusted=not changed and maps and strides and all(
                not v["unreadable"] and not v["changed"] for v in versions)
            rows.append(dict(flat=22+j,input_differences=changed,
                             comparable=trusted,score_digest_equal=a["score"][j]==b["score"][j]))
        out["layers"].append(dict(layer=layer,physical=5,versions=versions,page_map_equal=maps,
                                  strides_equal=strides,rows=rows))
    out["boundary_comparable"]=True
    out["comparable"]=all(r["comparable"] for s in out["layers"] for r in s["rows"])
    return out


def checked(job,owner):
    result=split.audit(job,owner)
    result["reference_exact"]=result["ordered_exact"]
    result["ordered_exact"]=bool(result["reference_exact"] and result["extra"]["probe"]["exact"])
    return result


if __name__=="__main__":
    me=sys.modules[__name__]
    if sys.argv[1:2]==["compare"]:
        check(len(sys.argv)==4 and digest(Path(pair.__file__))==PAIR,"comparison arguments or source")
        res=private(pair.compare,w=me)(*(json.loads(Path(p).read_bytes()) for p in sys.argv[2:]))
        print(json.dumps(res,sort_keys=True,allow_nan=False))
        if not res["comparable"]:
            raise SystemExit(2)
    else:
        private(split.main,audit=checked)(me)
