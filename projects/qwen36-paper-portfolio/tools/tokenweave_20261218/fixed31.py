"""Step 824, all four ranks. Perturb only the contents of a private FIA-v1
workspace, holding addresses fixed across four shadow calls within a layer.
The installed score and the sampler are neither replaced nor fed a replay.
"""
import json
from hashlib import sha256
from pathlib import Path
import sys

import stream31 as stream
import interleave30 as memory
from stream31 import check,digest,w,private,split,live,kv,pair,LAYERS

PINS={stream:"01b2a5e65f6a09216d50a6767b0f0f7387fb6f9f2084f317981caff811f510dc",
      memory:"43de185b46709c80cb23b386e1b64efb7482bc4746739cee8900b536f924eb6f"}
FOCUS=(3,7,43)
NAMES=("native","A1","B1","B2","A2")
FILLS=(0,63,63,0)
MIB=1024**2
OBSERVED=222543872
CAP=224*MIB
RESERVE=160*MIB
HEADROOM=24*MIB

LIVE=r'''
def _fixed_meta31(x):
    return dict(shape=list(x.shape),stride=list(x.stride()),dtype=str(x.dtype),
                contiguous=bool(x.is_contiguous()),offset=int(x.storage_offset()),
                device=str(x.device),bytes=int(x.numel()*x.element_size()))


def _fixed_layout31(kw,result):
    k,v=kw["key"],kw["value"]
    same=k.untyped_storage().data_ptr()==v.untyped_storage().data_ptr()
    return dict(inputs={n:_fixed_meta31(kw[n]) for n in _FIELDS31},
                native=_fixed_meta31(result[0]),kv_shared_storage=same,
                v_minus_k_bytes=int(v.data_ptr()-k.data_ptr()) if same else None,
                q_lengths=list(kw["actual_seq_lengths"]),kv_lengths=list(kw["actual_seq_lengths_kv"]))


def _fixed_check31(ok,reason):
    if not ok:
        raise ValueError("fixed31 "+reason)


def _fixed_abi31(t,kw,y):
    q,k,v,m,b=(kw[n] for n in _FIELDS31)
    _fixed_check31(tuple(q.shape)==tuple(y.shape)==(25,6,256)
                   and q.dtype==y.dtype==k.dtype==v.dtype==t.bfloat16 and k.shape==v.shape
                   and tuple(k.shape[1:]) in ((128,256),(1,128,256),(128,1,256))
                   and all(x.view(len(x),128,256).stride()==(65536,256,1) for x in (k,v))
                   and v.data_ptr()-k.data_ptr()==65536
                   and v.untyped_storage().data_ptr()==k.untyped_storage().data_ptr()
                   and all(x.device==q.device for x in (k,v,b,m,y))
                   and tuple(m.shape)==(2048,2048) and m.dtype in (t.uint8,t.int8,t.bool)
                   and b.ndim==2 and len(b)>=13 and 260<=b.shape[1]<=8192
                   and b.dtype in (t.int32,t.int64) and list(kw["actual_seq_lengths_kv"])==_KV29
                   and list(kw["actual_seq_lengths"])==list(range(2,25,2))+[25]
                   and (kw["input_layout"],kw["sparse_mode"],kw["block_size"],kw["num_heads"],
                        kw["num_key_value_heads"],kw["scale"])==("TND",3,128,6,1,0.0625),
                   "unsupported ABI")


def _fixed_bound31(xs):
    return [(id(x),x.data_ptr(),x.untyped_storage().data_ptr(),x.storage_offset(),
             tuple(x.shape),tuple(x.stride()),x.dtype,x.device) for x in xs]


def _fixed_alias31(live,owned):
    # Check full storage spans, including interleaved views and nonzero offsets.
    def span(x):
        s=x.untyped_storage()
        return int(s.data_ptr()),int(s.data_ptr()+s.nbytes())
    spans=[span(x) for x in live if x.numel()]
    for x in owned:
        start,end=span(x)
        _fixed_check31(0<start<end and all(end<=a or start>=b for a,b in spans),
                       "overlapping storage")
        spans.append((start,end))


def _fixed_inputs31(target):
    import json
    b=target["batch31"]
    slots=[{k:v for k,v in row.items() if k!="score"} for row in b["slots"]]
    return dict(slot_digests=[sha256(json.dumps(row,sort_keys=True).encode()).hexdigest()
                              for row in slots],mask=b["mask"],
                table_dtype=b["table_dtype"],mask_dtype=b["mask_dtype"],writes=b["writes31"])


def _fixed_mem31(t,tn,rec,phase,required):
    item=dict(phase=phase)
    rec["budgets"].append(item)
    _budget30(t,tn,item,required)
    start=rec["budgets"][0]["allocated"]
    _fixed_check31(item["allocated"]-start<=_CAP31+_PAD31,"allocator growth")


def _fixed_replay31(t,tn,kw,result,rec,entered):
    y=result[0]
    q=kw["query"]
    _,stream,signature=entered
    inputs=[kw[n] for n in _FIELDS31]
    live=inputs+[x for x in result if t.is_tensor(x)]
    native_bound=_fixed_bound31(live)
    base_v=_versions31(kw)
    stream_id=_stream31(t)
    def stable():
        _fixed_check31(not t.npu.is_current_stream_capturing() and t.npu.current_stream()==stream
                       and _stream31(t)==stream_id
                       and _binding31(t,kw)==signature and _fixed_bound31(live)==native_bound
                       and _versions31(kw)==base_v,"live binding or version")
        _fixed_abi31(t,kw,y)
    stable()
    _fixed_mem31(t,tn,rec,"entry",_CAP31+_PAD31+_KEEP31)
    # The helper returns a real allocation. Refuse an ABI drift before
    # writing any bytes. Never fill a caller's workspace or an aliased slice.
    ws=tn._npu_fused_infer_attention_score_get_max_workspace(**kw)
    rec["workspace"]=_fixed_meta31(ws)
    rec["storage_bytes"]=int(ws.untyped_storage().nbytes())
    _fixed_check31(ws.device==q.device and ws.is_contiguous() and ws.storage_offset()==0
                   and ws.numel()*ws.element_size()==_OBSERVED31
                   and _OBSERVED31<=rec["storage_bytes"]<=_CAP31,"workspace ABI")
    _fixed_mem31(t,tn,rec,"workspace",_PAD31+_KEEP31)
    _fixed_check31(_OBSERVED31<=rec["budgets"][-1]["allocated"]-rec["budgets"][0]["allocated"]<=_CAP31,
                   "workspace allocation")
    dest=t.empty(q.shape,device=q.device,dtype=q.dtype)
    lse=t.empty(1,device=q.device,dtype=q.dtype)
    saves=[t.empty_like(dest) for _ in _ORDER31]
    owned=[ws,dest,lse]+saves
    _fixed_alias31(live,owned)
    bindings=_fixed_bound31(owned)
    rec.update(dest=_fixed_meta31(dest),lse=_fixed_meta31(lse),disjoint=True)
    saves[0].copy_(y)
    rec["order"].append("native")
    rec["versions"].append(base_v)
    for i,byte in enumerate(_FILLS31,1):
        stable()
        _fixed_check31(_fixed_bound31(owned)==bindings,"private binding")
        ws.view(t.uint8).fill_(byte)
        dest.zero_()
        lse.zero_()
        rec["versions"].append(_versions31(kw))
        out=tn.npu_fused_infer_attention_score.out(**kw,workspace=ws,out=[dest,lse])
        rec["order"].append(_ORDER31[i])
        rec["fills"].append(byte)
        rec["versions"].append(_versions31(kw))
        stable()
        _fixed_check31(_fixed_bound31(owned)==bindings and out[0].data_ptr()==dest.data_ptr()
                       and out[0].shape==dest.shape and out[0].dtype==dest.dtype,"shadow binding")
        saves[i].copy_(dest)
        # All reads below follow the score on its original stream.
        _fixed_check31(bool(t.isfinite(saves[i]).all().item()),"nonfinite shadow")
        _fixed_mem31(t,tn,rec,_ORDER31[i],_KEEP31)
    rec["fixed_addresses"]=True
    for j in range(1,len(saves)):
        for i in range(j):
            name=_ORDER31[i]+"_"+_ORDER31[j]
            rec["diffs"][name]=_delta30(t,saves[i],saves[j])
    stable()
    _fixed_check31(_delta30(t,saves[0],y)["total"]==0,"native changed")
    rec["native_preserved"]=True


def _fixed_run31(t,tn,kw,result,layer,entered,info,post):
    rec=dict(layer=layer,complete=False,order=[],fills=[],budgets=[],versions=[],diffs={})
    try:
        rec["geometry"]=_fixed_layout31(kw,result)
        if layer not in _FOCUS31:
            return rec
        _fixed_check31(info["slots_valid"] and info["cache_bound"] and len(info["writes"])==1
                       and info["writes"][0]["entry"]==info["writes"][0]["exit"]==info["pre"]
                       ==info["consumer"]==info["exit"]==_stream31(t),"writer/consumer")
        _fixed_abi31(t,kw,result[0])
        rec["before"]=_fixed_inputs31(entered[0])
        rec["after_native"]=_fixed_inputs31(_enter31(t,kw,layer)[0])
        _fixed_check31(rec["before"]==rec["after_native"],"native input change")
        _fixed_replay31(t,tn,kw,result,rec,entered)
        # No scratch retained across layers. The next genuine FIA must still
        # be able to allocate its own full workspace.
        rec["after"]=_fixed_inputs31(_enter31(t,kw,layer)[0])
        rec["versions"].append(_versions31(kw))
        _fixed_check31(rec["after"]==rec["before"] and _binding31(t,kw)==entered[2]
                       and _stream31(t)==info["exit"],"post input change")
        _,heads=_heads31(t,result[0])
        _fixed_check31(heads==post["pre"]["batch31"]["heads31"],"native score changed")
        rec["complete"]=True
    except Exception as exc:
        msg=str(exc)
        rec["error"]=msg[:100] if msg.startswith(("fixed31 ","interleave30 ")) else type(exc).__name__
    return rec
'''


def render(obs):
    for module,pin in PINS.items():
        check(digest(Path(module.__file__))==pin,"fixed31 dependency drift")
    site=stream.render(obs)
    body=w.free21.patch(site,w.sha(site),[
        ('                    cell[1]["stream31"]=info31',
         '''                    cell[1]["stream31"]=info31
                    cell[1]["fixed31"]=_fixed_run31(t,tn,kwargs,result,layer,entered,info31,cell[1])''')])
    src=memory.LIVE
    helpers=(src[src.index("def _ensure30("):src.index("def _mapping30(")]+
             src[src.index("def _delta30("):src.index("def _one30(")]+
             src[src.index("def _budget30("):src.index("def _shadow30(")])
    helpers=helpers.replace("def _budget30(t,tn,entry):","def _budget30(t,tn,entry,_REQUIRED30):")
    constants=dict(_FOCUS31=FOCUS,_ORDER31=NAMES,_FILLS31=FILLS,_OBSERVED31=OBSERVED,
                   _CAP31=CAP,_KEEP31=RESERVE,_PAD31=HEADROOM)
    body+=("".join("\n%s=%r\n"%(n,v) for n,v in constants.items())+helpers+LIVE).encode()
    check(body.count(b"result=op(*args,**kwargs)")==2 and
          body.count(b"out=tn.npu_fused_infer_attention_score.out(")==1,"shadow site")
    compile(body,"<tw_observe.fixed31>","exec")
    return body


def pattern(diffs):
    totals={}
    for j in range(1,len(NAMES)):
        for i in range(j):
            name=NAMES[i]+"_"+NAMES[j]
            row=diffs[name]
            counts=row["per_head"]
            check(len(counts)==25 and all(len(r)==6 and all(type(x) is int and 0<=x<=256 for x in r)
                                          for r in counts),"fixed31 counts")
            check(row["total"]==sum(map(sum,counts)) and row["row22"]==sum(counts[22])
                  and row["row23"]==sum(counts[23]),"fixed31 totals")
            totals[name]=row["total"]
    check(len(diffs)==10,"pair count")
    unstable=bool(totals["A1_A2"] or totals["B1_B2"])
    if not unstable:
        for a,b in (("A1","A2"),("B1","B2")):
            check(diffs["native_"+a]==diffs["native_"+b],"native pair conflict")
        check(diffs["A1_B1"]==diffs["A1_B2"]==diffs["B1_A2"]==diffs["B2_A2"],"ABBA conflict")
    state=("within_fill_drift" if unstable else "fill_sensitive" if totals["A1_B1"] else
           "native_differs" if totals["native_A1"] else "no_observed_difference")
    return state,totals


def summarize(cell,rank):
    d=cell["logical_kv"]
    x=d["fixed31"]
    layer=cell["layer"]
    out=dict(rank=rank,physical=rank+2,layer=layer,complete=False,exact=False,
             classification="incomplete",error=x.get("error"),order=x["order"])
    check(layer==x["layer"] and layer in FOCUS,"fixed31 layer")
    if not x["complete"]:
        return out
    check(x["complete"] is True and "error" not in x and x["fixed_addresses"] is True
          and x["native_preserved"] is True and x["disjoint"] is True and x["order"]==list(NAMES)
          and x["fills"]==list(FILLS),"fixed31 order")
    g=x["geometry"]
    pre=d["pre"]["batch31"]
    meta=g["inputs"]
    check(g["kv_shared_storage"] and g["v_minus_k_bytes"]==65536
          and g["q_lengths"]==list(range(2,25,2))+[25] and g["kv_lengths"]==stream.batch.LENS
          and meta["query"]["shape"]==g["native"]["shape"]==x["dest"]["shape"]==[25,6,256]
          and meta["key"]["shape"]==meta["value"]["shape"]
          and meta["key"]["stride"][0]==meta["value"]["stride"][0]==65536
          and meta["block_table"]["shape"][0]>=13 and meta["block_table"]["shape"][1]>=260
          and meta["atten_mask"]["shape"]==[2048,2048]
          and meta["block_table"]["dtype"]==pre["table_dtype"]
          and meta["atten_mask"]["dtype"]==pre["mask_dtype"]
          and all(meta[n]["dtype"]=="torch.bfloat16" for n in ("query","key","value"))
          and [meta[n]["stride"] for n in stream.batch.FIELDS]==d["stream31"]["metadata"]["strides"],
          "fixed31 geometry")
    check(x["workspace"]["bytes"]==OBSERVED and x["workspace"]["contiguous"] is True
          and x["workspace"]["offset"]==0 and OBSERVED<=x["storage_bytes"]<=CAP,"fixed31 scratch")
    records=x["budgets"]
    check([m["phase"] for m in records]==["entry","workspace",*NAMES[1:]],"fixed31 budgets")
    check(OBSERVED<=records[1]["allocated"]-records[0]["allocated"]<=CAP,"fixed31 private allocation")
    for i,m in enumerate(records):
        bound=RESERVE+(HEADROOM if i<2 else 0)+(CAP if i==0 else 0)
        check(m["required"]==bound and m["free"]+m["whole"]>=bound
              and 0<=m["whole"]<=m["cached"]<=m["reserved"] and
              m["allocated"]-records[0]["allocated"]<=CAP+(0 if i==1 else HEADROOM),
              "fixed31 reserve")
    rows=[{k:v for k,v in row.items() if k!="score"} for row in pre["slots"]]
    original=dict(slot_digests=[sha256(json.dumps(r,sort_keys=True).encode()).hexdigest() for r in rows],
                  mask=pre["mask"],table_dtype=pre["table_dtype"],mask_dtype=pre["mask_dtype"],
                  writes=pre["writes31"])
    check(len(rows)==13 and x["before"]==x["after_native"]==x["after"]==original,
          "fixed31 logical change")
    versions=x["versions"]
    check(len(versions)==10 and all(len(row)==5 for row in versions),"fixed31 versions")
    readable=all(type(n) is int and n>=0 for row in versions for n in row)
    stable=readable and all(row==pre["versions"][0] for row in versions+pre["versions"])
    state,totals=pattern(x["diffs"])
    out.update(complete=True,readable=readable,stable=stable,classification=state,totals=totals,
               exact=stable and stream.summarize(cell,rank)["eligible"] and state=="no_observed_difference")
    return out


def inspect_probe(probe):
    if not probe["complete"]:
        return []
    items=[]
    for rank,r in enumerate(probe["ranks"]):
        for c in r["layers"]:
            f=c["logical_kv"]["fixed31"]
            if c["layer"] in FOCUS:
                items.append(summarize(c,rank))
            else:
                check(not f["order"] and not f["budgets"] and not f["complete"]
                      and f["layer"]==c["layer"] and "geometry" in f,"off-target shadow")
    check([(x["rank"],x["layer"]) for x in items]==[(r,l) for r in range(4) for l in FOCUS],
          "fixed31 coverage")
    return items


def extract(ctx,owner,arm,rows):
    result=stream.extract(ctx,owner,arm,rows)
    items=inspect_probe(result)
    result.update(fixed31=items,fixed_complete=len(items)==12 and all(i["complete"] for i in items),
                  fixed_exact=len(items)==12 and all(i["exact"] for i in items),
                  shadow_layers=list(FOCUS),scratch_reused_within_layer=True,
                  shadow_replaces_native=False,causal_attribution=False)
    return result


def checked(job,owner):
    result=stream.checked(job,owner)
    result["stream_ordered_exact"]=result["ordered_exact"]
    result["ordered_exact"]=bool(result["ordered_exact"] and result["extra"]["probe"]["fixed_exact"])
    return result


def compare(left,right):
    out=stream.compare(left,right)
    items=[inspect_probe(z) for z in (left,right)]
    check(all(rows==z["fixed31"] for rows,z in zip(items,(left,right))),"fixed31 summary drift")
    out["fixed31"]=items
    out["comparable"]=bool(out["comparable"] and all(len(rows)==12 and all(r["exact"] for r in rows)
                                                    for rows in items))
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
        check(sys.argv[2:3] in (["A"],["P"],["C"]),"A/P/C only")
        private(split.main,audit=checked)(me)
