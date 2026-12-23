"""Observe eight v2+LSE scores only after S109 has finished both native replays.

The target has already returned. No KV/state writes, score selection, model
substitution or timing claims. The observer exports digests and counts only.
"""
from hashlib import sha256
import json
from math import prod
from pathlib import Path
import re


LIVE = rb'''
def _body126(t,kw,rows):
    fixed=dict(input_layout="TND",num_heads=6,num_key_value_heads=1,scale=0.0625,
               sparse_mode=3,block_size=128)
    q,k,v,mask,table=(kw[x] for x in _FIELDS69)
    ql=kw["actual_seq_lengths"]
    kv=kw["actual_seq_lengths_kv"]
    _need41(set(kw)==set(_FIELDS69)|set(fixed)|{"actual_seq_lengths","actual_seq_lengths_kv"}
            and all(kw[key]==x for key,x in fixed.items()) and list(ql)==_LENGTHS69
            and list(kv)==[p+w for _,p,w in rows] and tuple(q.shape)==(25,6,256)
            and k.shape==v.shape and tuple(k.shape[1:]) in ((128,256),(1,128,256),(128,1,256))
            and q.dtype==k.dtype==v.dtype==t.bfloat16 and all(kw[x].device==q.device for x in _FIELDS69)
            and tuple(mask.shape)==(2048,2048) and mask.dtype in (t.bool,t.uint8,t.int8)
            and table.dtype in (t.int32,t.int64) and table.ndim==2 and len(table)>=13
            and table.shape[1]*128>=max(kv),"S126 native ABI")
    return dict(query=q,key=k,value=v,atten_mask=mask,block_table=table,
                actual_seq_qlen=ql,actual_seq_kvlen=kv,block_size=128,num_query_heads=6,
                num_key_value_heads=1,softmax_scale=0.0625,input_layout="TND",
                sparse_mode=3,inner_precise=0,pre_tokens=2147483647,next_tokens=2147483647,
                learnable_sink=None,return_softmax_lse=True)


def _unchanged126(t,kw,live,c):
    _need41(_snap109(t,kw["query"])==c["snap"]["query"] and _snap109(t,live)==c["snap"]["score"]
            and _sha41(kw["atten_mask"].cpu().contiguous().numpy()).hexdigest()==c["mask"],
            "S126 query, live or mask")
    for slot in c["slots"]:
        j,n,w=slot["slot"],slot["n"],slot["width"]
        active=kw["block_table"][j,:(n+127)//128].cpu().contiguous()
        _need41(_sha41(active.numpy()).hexdigest()==slot["table"],"S126 table")
        ids=active.to(device=kw["key"].device,dtype=t.int64)
        for key in ("key","value"):
            _need41(_kv69(t,kw[key],ids,n,w)==slot[key],"S126 logical "+key)


def _repeat126(t,op,body,live):
    # No comparison, feedback or answer access between the eight launches.
    held=[op(**body) for _ in range(8)]
    t.npu.current_stream().synchronize()
    fields=[body[k] for k in _FIELDS69]+[live]
    avoid={x.untyped_storage().data_ptr() for x in fields}
    ptrs=set()
    for y,lse in held:
        _need41(y.shape==live.shape and y.dtype==live.dtype==t.bfloat16 and
                t.is_tensor(lse) and lse.dtype==t.float32 and lse.numel()==150 and
                lse.shape==held[0][1].shape and y.device==live.device==lse.device,"S126 output ABI")
        ptrs.update(x.untyped_storage().data_ptr() for x in (y,lse))
    _need41(len(ptrs)==16 and ptrs.isdisjoint(avoid),"S126 aliased output")
    def host(x):
        return x.detach().cpu().contiguous()
    def delta(a,b):
        return (a.view(t.int16)!=b.view(t.int16)).reshape(25,-1).sum(dim=1).tolist()
    anchor=host(live)
    first=host(held[0][0])
    previous=first
    trials=[]
    for y,lse in held:
        a,z=host(y),host(lse)
        hashes=[_sha41(row).hexdigest() for row in a.view(t.uint8).numpy()]
        trials.append(dict(score=hashes,nonfinite=int((~t.isfinite(a)).sum()),
             live=delta(a,anchor),first=delta(a,first),previous=delta(a,previous),
             lse=dict(dtype=str(z.dtype),shape=list(z.shape),numel=z.numel(),
                      nonfinite=int((~t.isfinite(z)).sum()),
                      sha256=_sha41(z.view(t.uint8).numpy()).hexdigest())))
        previous=a
    return trials


def _shadow126(t,probe,step,rows,line):
    if (step!=822 or line["kind"]!="chain" or line["step"]!=step or
            line["layout"]!="a8d51a38e660ae9dd918d95133a6211dc66d6c13a2bdcf7c8444f8cc11ed843c"
            or len(rows)!=13 or [w for _,_,w in rows]!=[2]*12+[1]
            or not all(32768<=p<32768+511 for _,p,_ in rows)
            or t.npu.is_current_stream_capturing()):
        return
    from vllm_ascend.device import device_op
    tn=device_op.torch_npu
    v2=tn.npu_fused_infer_attention_score_v2
    _need41(str(tn.__version__).split("+")[0]=="2.10.0.post7"
            and [c["layer"] for c in line["calls"]]==[3,11],"S126 binding")
    stream=t.npu.current_stream()
    for c in line["calls"]:
        i=c["layer"]
        if i not in probe.fia:
            continue
        op,kw=probe.fia[i]
        _need41(op is tn.npu_fused_infer_attention_score and v2 is not op
                and len(c["replay"])==3 and len(c["slots"])==13,"S126 live operator")
        live=probe.blocks[i]["score"]
        body=_body126(t,kw,rows)
        args={k:list(x) if isinstance(x,(list,tuple)) else x for k,x in body.items() if k not in _FIELDS69}
        fields=tuple(kw[k] for k in _FIELDS69)+(live,)
        def signature():
            return _binding69(fields),[_version69(x) for x in fields]
        before=signature()
        trials=_repeat126(t,v2,body,live)
        _need41(t.npu.current_stream()==stream and signature()==before and
                all(kw[k] is body[k] for k in _FIELDS69) and
                all((list(body[k]) if isinstance(body[k],(list,tuple)) else body[k])==x
                    for k,x in args.items()),"S126 operand drift")
        _unchanged126(t,kw,live,c)
        c["shadow126"]=dict(api="npu_fused_infer_attention_score_v2",args=args,
            package=str(tn.__version__).split("+")[0],after_native=True,inputs_unchanged=True,
            shapes={k:list(kw[k].shape) for k in _FIELDS69},trials=trials)
'''


def attach(out):
    site = b'        line["calls"]=[_detail109(t,probe,i,rows,line["ready"]) for i in _LAYERS69]'
    if out.count(site) != 1 or b"_shadow126(" in out:
        raise ValueError("S126 S109 anchor")
    out = out.replace(site, site+b"\n        _shadow126(t,probe,step,rows,line)")+b"\n"+LIVE
    compile(out, "<S126>", "exec")
    return out


def need(ok, why):
    if not ok:
        raise ValueError("S126 "+why)


def digest(x):
    return type(x) is str and bool(re.fullmatch(r"[a-f0-9]{64}", x))


def count(x, limit):
    return type(x) is int and 0 <= x <= limit


def layer(c, ready, controls):
    import read109 as r
    detail = r.detail(c, ready)
    b = c["shadow126"]
    n = [s["n"] for s in c["slots"]]
    need(len(n)==13 and all(type(x) is int and 32768+w<=x<32768+511+w
                            for x,w in zip(n,[2]*12+[1])), "KV lengths")
    args = dict(actual_seq_qlen=list(range(2,25,2))+[25],actual_seq_kvlen=n,
                block_size=128,num_query_heads=6,num_key_value_heads=1,softmax_scale=0.0625,
                input_layout="TND",sparse_mode=3,inner_precise=0,pre_tokens=2147483647,
                next_tokens=2147483647,learnable_sink=None,return_softmax_lse=True)
    shapes = b["shapes"]
    need(b["inputs_unchanged"] is True and b["after_native"] is True and
         b["package"]=="2.10.0.post7" and b["api"]=="npu_fused_infer_attention_score_v2"
         and b["args"]==args and b["args"]["return_softmax_lse"] is True
         and shapes["query"]==[25,6,256] and shapes["atten_mask"]==[2048,2048]
         and shapes["key"]==shapes["value"] and shapes["key"][0]>0
         and shapes["key"][1:] in ([128,256],[1,128,256],[128,1,256])
         and len(shapes["block_table"])==2 and shapes["block_table"][0]>=13
         and shapes["block_table"][1]*128>=max(n), "dispatch")
    native=c["snap"]["score"]
    refs={}
    for tag,a in controls.items():
        comp = r.compare(a,c)
        refs[tag]=dict(native=comp,logical_inputs_equal=not any(comp[k] for k in ("key","value","query")),
                       table_equal=not comp["table"],shadow=[])
    trials=b["trials"]
    need(len(trials)==8, "eight repeated calls")
    differences=[]
    for j,d in enumerate(trials):
        scores=d["score"]
        z=d["lse"]
        need(len(scores)==25 and all(map(digest,scores)) and count(d["nonfinite"],25*1536)
             and z["dtype"]=="torch.float32" and type(z["numel"]) is int and z["numel"]==150
             and z["shape"]==trials[0]["lse"]["shape"] and all(type(x) is int and x>0 for x in z["shape"])
             and prod(z["shape"])==150 and count(z["nonfinite"],150) and digest(z["sha256"]), "output")
        delta={}
        for k,ref in (("live",native),("first",trials[0]["score"]),
                      ("previous",trials[max(0,j-1)]["score"])):
            rows=r.different(scores,ref)
            need(len(d[k])==25 and all(count(n,1536) for n in d[k]) and
                 rows==[i for i,n in enumerate(d[k]) if n], "BF16 word counts")
            delta[k]=dict(rows=rows,words=sum(d[k]))
        differences.append(delta)
        for tag,a in controls.items():
            refs[tag]["shadow"].append(r.different(scores,[h for s in a["slots"] for h in s["score"]]))
    return dict(layer=c["layer"],native=detail,control=refs,differences=differences,
                finite=not any(d["nonfinite"] or d["lse"]["nonfinite"] for d in trials),
                lse_shape=trials[0]["lse"]["shape"],unique_lse=len({d["lse"]["sha256"] for d in trials}),
                unique_scores=len({tuple(d["score"]) for d in trials}),
                equals_live=not any(d["live"]["words"] for d in differences))


def audit(line, a69, a72):
    import read109 as r
    rank=line["rank"]
    need(count(rank,3) and line["kind"]=="chain" and line["step"]==822 and line["layout"]==r.LAYOUT
         and type(line["ready"]) is bool and digest(line["plugin"]) and line["pid"]>0
         and [c["layer"] for c in line["calls"]]==[3,11], "service")
    for a in (a69,a72):
        need(a["step"]==822 and a["layout"]==r.LAYOUT and a["mode"]=="NONE"
             and a["candidate"] is False and a["rank"]==rank and a["physical"]==rank+2
             and [c["layer"] for c in a["calls"]]==[3,11], "reference")
    layers=[layer(c,line["ready"],dict(a69=a69["calls"][j],a72=a72["calls"][j]))
            for j,c in enumerate(line["calls"])]
    return dict(rank=rank, ready=line["ready"], layers=layers)


def read(root,ref69=None,ref72=None):
    import read109 as r
    root=Path(root)
    ranks=[]
    pins=[]
    plugins=set()
    for rank in range(4):
        path=root/f"chain109-r{rank}.jsonl"
        blob=path.read_bytes()
        pins.append(sha256(blob).hexdigest())
        rows=list(map(json.loads,blob.splitlines()))
        need(not path.is_symlink() and [x["kind"] for x in rows] in (["chain"],["mixed","chain"])
             and all(x["rank"]==rank and x["pid"]==rows[-1]["pid"] and
                     x["plugin"]==rows[-1]["plugin"] for x in rows), "rank binding")
        plugins.add(rows[-1]["plugin"])
        controls=[]
        for (owner,hashes),directory in zip(r.CONTROL.items(),(ref69,ref72)):
            d=Path(directory) if directory is not None else root.parent.parent/owner/"Aobs"
            refs=r.read(d/"q38_tap69"/f"rank-{rank}.jsonl",hashes[rank])
            a,=[e for e in refs if e["step"]==822 and e["layout"]==r.LAYOUT]
            controls.append(a)
        ranks.append(audit(rows[-1],*controls))
    need(len(plugins)==1,"one plugin")
    layers=[c for rank in ranks for c in rank["layers"]]
    return dict(step=822,chain109=pins,plugin=plugins.pop(),ranks=ranks,calls=64,
                finite=all(c["finite"] for c in layers),
                repeat_stable=all(c["unique_scores"]==1 for c in layers),
                equals_live=all(c["equals_live"] for c in layers),formal=False,
                numerical_gate_passed=False,timing_authorized=False,model_throughput_credit=False)
