"""S127. Route natural ragged target decode to one v2+LSE call per layer.

Only the observer scope is fixed to step 822. No reference is consulted
when dispatching or returning a score. Mixed S126 windows are unchanged.
"""
from hashlib import sha256
import json
from math import prod
from pathlib import Path

import attach126 as a


LIVE=rb'''
_layers127=tuple(range(3,64,4))
_open127=set()


def _eligible127(ctx,rows,prompts):
    return (len(rows)>1 and ctx.cudagraph_runtime_mode.name=="NONE"
            and not getattr(ctx,"capturing",False)
            and [w for _,_,w in rows]==[2]*(len(rows)-1)+[1]
            and all(p>=int(prompts[i]) for i,(_,p,_) in enumerate(rows)))


def _score127(t,tn,kw,layer,rows,calls,probe):
    # This callback replaces the functional call inside a private copy
    # of the installed adapter. Keep its *unpatched* v1 for post-forward.
    v1=tn.npu_fused_infer_attention_score
    v2=tn.npu_fused_infer_attention_score_v2
    _need41(v1 is not v2 and len(calls)<16 and _layers127[len(calls)]==layer,"S127 dispatch")
    body=_body126(t,kw,rows)
    q=kw["query"]
    stream=t.npu.current_stream()
    score,lse=v2(**body)
    _need41(t.npu.current_stream()==stream and t.is_tensor(score) and t.is_tensor(lse)
            and score.shape==q.shape and score.dtype==t.bfloat16 and lse.dtype==t.float32
            and lse.numel()==6*len(q) and score.device==lse.device==q.device,"S127 ABI")
    ptrs={x.untyped_storage().data_ptr() for x in (score,lse)}
    _need41(len(ptrs)==2 and 0 not in ptrs and
            ptrs.isdisjoint(kw[k].untyped_storage().data_ptr() for k in _FIELDS69),"S127 alias")
    if probe is not None and layer in _LAYERS69:
        _need41(layer not in probe.fia,"S127 duplicate")
        probe.save(layer,"query",q)
        probe.save(layer,"score",score)
        held=dict(kw,query=probe.blocks[layer]["query"],block_table=_clone109(kw["block_table"]),
                  atten_mask=_clone109(kw["atten_mask"]),actual_seq_lengths=list(kw["actual_seq_lengths"]),
                  actual_seq_lengths_kv=list(kw["actual_seq_lengths_kv"]))
        probe.fia[layer]=v1,held
    calls.append((layer,score,lse))
    # The installed upstream consumes item zero only, as in S52 and S100.
    return score,None


def _install127(t,stack,layers,rows,calls,probe):
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    tn=device_op.torch_npu
    _need41(backend.DeviceOperator is device_op.BaseDeviceAdaptor and
            str(tn.__version__).split("+")[0]=="2.10.0.post7" and len(layers)==64,"S127 stack")
    for i in _layers127:
        impl=layers[i].self_attn.attn.impl
        _need41(type(impl) is backend.AscendAttentionBackendImpl
                and "forward_fused_infer_attention" not in vars(impl),"S127 owner")
        impl.forward_fused_infer_attention=_bind127(t,backend,tn,impl,i,rows,calls,probe)
        stack.callback(delattr,impl,"forward_fused_infer_attention")


def _records127(t,calls):
    _need41([i for i,_,_ in calls]==list(_layers127),"S127 layer coverage")
    values=[x for _,y,z in calls for x in (y,z)]
    _need41(len({x.untyped_storage().data_ptr() for x in values})==32,"S127 reused output")
    records=[]
    for i,y,z in calls:
        score=y.detach().cpu().contiguous()
        lse=z.detach().cpu().contiguous()
        records.append(dict(layer=i,score=[_sha41(r).hexdigest() for r in score.view(t.uint8).numpy()],
            nonfinite=int((~t.isfinite(score)).sum()),lse=dict(shape=list(lse.shape),dtype=str(lse.dtype),
                numel=lse.numel(),nonfinite=int((~t.isfinite(lse)).sum()),
                sha256=_sha41(lse.reshape(-1).view(t.uint8).numpy()).hexdigest())))
    return records


def _route127(t,worker,root,step,rows,ctx,prompts,call):
    from contextlib import ExitStack
    from tw_capture import physical
    rank=t.distributed.get_rank()
    route=_eligible127(ctx,rows,prompts)
    if route:
        from vllm_ascend.attention import attention_v1 as backend
        spec=getattr(worker,"speculative_config",None)
        if spec is None:
            spec=getattr(getattr(worker,"vllm_config",None),"speculative_config",None)
        route=(not backend._EXTRA_CTX.capturing and not backend._EXTRA_CTX.is_draft_model
               and not t.npu.is_current_stream_capturing() and
               getattr(spec,"num_speculative_tokens",None)==1 and
               getattr(spec,"method",None) in ("mtp","qwen3_5_mtp"))
    calls=[]
    if not route:
        result=_joint126(t,worker,root,step,rows,ctx,call)
    else:
        _need41(physical(rank)==rank+2 and t.npu.current_device()==rank
                and t.distributed.get_world_size()==4,"S127 rank")
        _flush126(t,root)
        # Step and layout constrain observation only. The functional route,
        # layer coverage and return are identical on every eligible step.
        if step==822 and _select69(ctx,rows):
            result=_run109(t,worker,root,step,rows,"chain",call,calls)
        else:
            layers=getattr(worker.model,"language_model",worker.model).model.layers
            with ExitStack() as stack:
                _install127(t,stack,layers,rows,calls,None)
                result=call()
    records=_records127(t,calls) if route else []
    line=dict(rank=rank,physical=rank+2,pid=_os41.getpid(),step=step,mode=ctx.cudagraph_runtime_mode.name,
              widths=[w for _,_,w in rows],active=route,count=len(records),calls=records,
              layout=_sha41(_json41.dumps(rows,separators=(",",":")).encode()).hexdigest())
    path=root/("route127-r%d.jsonl"%rank)
    _need41(not path.is_symlink(),"S127 output")
    with path.open("a" if rank in _open127 else "x") as f:
        print(_json41.dumps(line,separators=(",",":"),allow_nan=False),file=f)
    _open127.add(rank)
    return result
'''


def render(blob):
    out=a.render(blob)
    src=a.tap69.LIVE
    bind=src[src.index(b"def _bind69"):src.index(b"def _run69")]
    for left,right in (
        (b"_bind69(t,backend,tn,impl,layer,rows,calls)",b"_bind127(t,backend,tn,impl,layer,rows,calls,probe)"),
        (b"_score69(t,tn.npu_fused_infer_attention_score,kwargs,layer,rows,calls)",
         b"_score127(t,tn,kwargs,layer,rows,calls,probe)"),
        (b"m.num_actual_tokens==25",b"m.num_actual_tokens==2*len(rows)-1")):
        bind=a.once(bind,left,right)
    for left,right in (
        (b"answer=_joint126(torch,self,where.parent,step+1,rows,ctx,",
         b"answer=_route127(torch,self,where.parent,step+1,rows,ctx,b.num_prompt_tokens,"),
        (b'    if _mode109(ctx,rows)=="chain":\n        return _run109(t,worker,root,step,rows,"chain",call)\n',b""),
        (b"_LAYERS69=(3,11)",b"_LAYERS69=(3,11,15)"),
        (b"for i in (3,11):",b"for i in _LAYERS69:"),
        (b"def _run109(t,runner,root,step,rows,kind,call):",
         b"def _run109(t,runner,root,step,rows,kind,call,calls127):"),
        (b'''            for i in _LAYERS69:
                impl=layers[i].self_attn.attn.impl
                bind(impl,"forward_fused_infer_attention",_local109(impl,probe.see(i)))''',
         b'''            _install127(t,stack,layers,rows,calls127,probe)
            for i in _LAYERS69:'''),
        (b'    for trial in range(3):',b'    row["native127"]=[]\n    for trial in range(3):'),
        (b'        data=probe.after(i,score)',b'''        if trial:
            row["native127"].append(_snap109(t,score))
        data=probe.after(i,score)'''),
        (b'        _shadow126(t,probe,step,rows,line)',b'''        _shadow126(t,probe,step,rows,line)
        active={d["layer"]:d for d in _records127(t,calls127)}
        for c in line["calls"]:
            c["active127"]=active[c["layer"]]
            _need41(c["active127"]["score"]==c["snap"]["score"],"S127 live binding")'''),
        (b'and [c["layer"] for c in line["calls"]]==[3,11]',b'and [c["layer"] for c in line["calls"]]==[3,11,15]'),
        (b"list(ql)==_LENGTHS69",b"list(ql)==list(range(2,2*len(rows),2))+[2*len(rows)-1]"),
        (b"and tuple(q.shape)==(25,6,256)",b"and tuple(q.shape)==(2*len(rows)-1,6,256)"),
        (b"and table.ndim==2 and len(table)>=13",b"and table.ndim==2 and len(table)>=len(rows)")):
        out=a.once(out,left,right)
    out+=b"\n"+bind+LIVE
    compile(out,"<S127>","exec")
    return out


def need(ok,name):
    if not ok:
        raise ValueError("S127 "+name)


def lines(path):
    raw=path.read_bytes()
    need(raw.endswith(b"\n") and not path.is_symlink(),"record")
    return sha256(raw).hexdigest(),[json.loads(row) for row in raw.splitlines()]


def check(root,rank):
    pin,events=lines(root/f"route127-r{rank}.jsonl")
    _,(head,*cache)=lines(root/"q38_cache41"/f"rank-{rank}.jsonl")
    _,(sampler,*samples)=lines(root/"q38_observe"/f"sample-{rank}.jsonl")
    need(head["rank"]==sampler["rank"]==rank and head["candidate"] is True
         and head["pid"]==sampler["pid"] and head["physical"]==rank+2
         and len(events)==len(samples)==len(cache)>0,"worker binding")
    active=[]
    total=bad=0
    for step,(event,c,s) in enumerate(zip(events,cache,samples),1):
        rows=[x[:3] for x in s["rows"]]
        widths=[x[2] for x in rows]
        expected=(c["mode"]=="NONE" and len(rows)>1 and widths==[2]*(len(rows)-1)+[1]
                  and all(x[1]>=head["length"] for x in rows))
        need(event["rank"]==rank and event["physical"]==rank+2 and event["pid"]==head["pid"]
             and event["step"]==c["step"]==step and event["mode"]==c["mode"]
             and event["layout"]==c["layout"]==sha256(json.dumps(rows,separators=(",",":")).encode()).hexdigest()
             and event["widths"]==widths and event["active"] is expected
             and event["count"]==len(event["calls"])
             and [d["layer"] for d in event["calls"]]==(list(range(3,64,4)) if expected else []),
             "coverage")
        if not expected:
            continue
        active.append(step)
        n=sum(widths)
        for d in event["calls"]:
            z=d["lse"]
            need(len(d["score"])==n and all(map(a.shadow126.digest,d["score"]))
                 and a.shadow126.count(d["nonfinite"],n*1536) and z["dtype"]=="torch.float32"
                 and z["numel"]==prod(z["shape"])==n*6 and all(type(x) is int and x>0 for x in z["shape"])
                 and a.shadow126.count(z["nonfinite"],n*6) and a.shadow126.digest(z["sha256"]),"return")
            total+=1
            bad+=int(bool(d["nonfinite"] or z["nonfinite"]))
    _,(chain,)=lines(root/f"chain109-r{rank}.jsonl")
    need(822 in active and chain["step"]==822 and chain["layout"]==events[821]["layout"]
         and chain["rank"]==rank and chain["pid"]==head["pid"] and chain["kind"]=="chain"
         and [d["layer"] for d in chain["calls"]]==[3,11,15],"diagnostic")
    for d in chain["calls"]:
        a.shadow126.layer(d,chain["ready"],{})
        y=d["active127"]
        need(y==events[821]["calls"][d["layer"]//4] and y["score"]==d["snap"]["score"]
             and len(d["native127"])==2 and
             all(len(rows)==25 and all(map(a.shadow126.digest,rows)) and
                 d["replay"][i+1]["score"]==[j for j,h in enumerate(rows) if h!=y["score"][j]]
                 for i,rows in enumerate(d["native127"])),"live or v1 replay")
    return dict(rank=rank,sha256=pin,steps=len(events),active_steps=active,calls=total,
                nonfinite_calls=bad,ready=chain["ready"])


def read(root):
    root=Path(root)
    result=a.read(root)
    ranks=[check(root,i) for i in range(4)]
    need(all(r["active_steps"]==ranks[0]["active_steps"] and r["steps"]==ranks[0]["steps"]
             for r in ranks),"rank coverage")
    result["route127"]=dict(ranks=ranks,calls=sum(r["calls"] for r in ranks),
                            nonfinite_calls=sum(r["nonfinite_calls"] for r in ranks),
                            formal=False,numerical_gate_passed=False)
    return result
