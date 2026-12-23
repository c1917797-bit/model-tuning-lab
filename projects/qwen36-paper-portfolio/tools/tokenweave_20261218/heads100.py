"""S100. Apply six independent Q heads to the measured eager TND geometry.

Keep the query rows, shared KV and lengths intact. No reference output,
retry, host-side tensor inspection or duplicated layer invocation. Only the
installed adapter whose caller discards the LSE field may be bound here.
"""
from hashlib import sha256
import json
import observe97 as parent
import tap69


LIVE=b'''
_seen100=set()


def _eligible100(ctx,rows,prompt_sizes):
    return (len(rows)>1 and ctx.cudagraph_runtime_mode.name=="NONE" and
            not getattr(ctx,"capturing",False) and
            [q for _,_,q in rows]==[2]*(len(rows)-1)+[1] and
            all(p>=int(prompt_sizes[i]) for i,(_,p,q) in enumerate(rows)))


def _score69(t,op,kw,layer,rows,calls):
    q=kw["query"]
    n=len(rows)
    abi=dict(input_layout="TND",sparse_mode=3,num_heads=6,num_key_value_heads=1,
             block_size=128,scale=0.0625)
    keys={"query","key","value","atten_mask","block_table","actual_seq_lengths",
          "actual_seq_lengths_kv"}|set(abi)
    _need41(set(kw)==keys and all(kw[k]==v for k,v in abi.items()) and
            q.dtype==kw["key"].dtype==kw["value"].dtype==t.bfloat16 and
            tuple(q.shape)==(2*n-1,6,256) and
            list(kw["actual_seq_lengths"])==list(range(2,2*n,2))+[2*n-1] and
            list(kw["actual_seq_lengths_kv"])==[p+w for _,p,w in rows],"S100 layout")
    out=_heads97(t,op,kw)
    _need41(out.shape==q.shape and out.dtype==q.dtype and out.device==q.device,"S100 output")
    calls.append(layer)
    return out,None


def _apply100(t,runner,root,step,rows,call):
    from contextlib import ExitStack
    from tw_capture import physical
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    if backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model:
        return call()
    layers=getattr(runner.model,"language_model",runner.model).model.layers
    rank=t.distributed.get_rank()
    _need41(len(layers)==64 and physical(rank)==rank+2 and t.npu.current_device()==rank
            and not t.npu.is_current_stream_capturing(),"S100 target")
    calls=[]
    with ExitStack() as stack:
        for i in range(3,64,4):
            impl=layers[i].self_attn.attn.impl
            _need41(type(impl) is backend.AscendAttentionBackendImpl
                    and "forward_fused_infer_attention" not in vars(impl),"S100 impl")
            impl.forward_fused_infer_attention=_bind69(t,backend,device_op.torch_npu,impl,i,rows,calls)
            stack.callback(delattr,impl,"forward_fused_infer_attention")
        result=call()
    _need41(calls==list(range(3,64,4)),"S100 coverage")
    line=dict(rank=rank,step=step,pid=_os41.getpid(),widths=[q for _,_,q in rows],
              layout=_sha41(_json41.dumps(rows,separators=(",",":")).encode()).hexdigest(),
              layers=calls)
    with (root/("heads100-r%d.jsonl"%rank)).open("a" if rank in _seen100 else "x") as f:
        print(_json41.dumps(line,separators=(",",":")),file=f)
    _seen100.add(rank)
    return result
'''


def render(blob):
    if sha256(blob).hexdigest()!=parent.PARENT or blob.count(parent.ANCHOR)!=1:
        raise ValueError("S60 drift")
    source=tap69.LIVE
    bind=source[source.index(b"def _private69"):source.index(b"def _run69")]
    bind=bind.replace(b"m.num_actual_tokens==25",b"m.num_actual_tokens==2*len(rows)-1")
    split=parent.LIVE[parent.LIVE.index(b"def _heads97"):parent.LIVE.index(b"def _score69")]
    entry=b"""            if _os41.getenv("Q38_WEAVE_DIR") and _eligible100(ctx,rows,b.num_prompt_tokens):
                answer=_apply100(torch,self,where.parent,step+1,rows,lambda:old(self,*a,**kw))
            else:
                answer=old(self,*a,**kw)"""
    out=blob.replace(parent.ANCHOR,entry)+b"\n"+bind+split+LIVE
    compile(out,"<heads100>","exec")
    return out


def read(root):
    result=[]
    for rank in range(4):
        path=root/f"heads100-r{rank}.jsonl"
        events=[json.loads(line) for line in path.read_bytes().splitlines()]
        head,*cache=[json.loads(line) for line in
                     (root/"q38_cache41"/f"rank-{rank}.jsonl").read_bytes().splitlines()]
        frames=(root/"q38_observe"/f"sample-{rank}.jsonl").read_bytes().splitlines()[1:]
        expected=[]
        for i,(r,f) in enumerate(zip(cache,frames,strict=True),1):
            rows=json.loads(f)["rows"]
            w=[row[2] for row in rows]
            if (r["mode"]=="NONE" and len(w)>1 and w==[2]*(len(w)-1)+[1] and
                    all(row[1]>=32768 for row in rows)):
                expected.append(dict(rank=rank,pid=head["pid"],step=i,layout=r["layout"],
                                     widths=w,layers=list(range(3,64,4))))
        if not events or events!=expected:
            raise ValueError("S100 incomplete activation")
        result.append(dict(rank=rank,steps=[x["step"] for x in events],
                           calls=16*len(events),hash=sha256(path.read_bytes()).hexdigest()))
    if any(x["steps"]!=result[0]["steps"] for x in result):
        raise ValueError("S100 rank disagreement")
    return result
