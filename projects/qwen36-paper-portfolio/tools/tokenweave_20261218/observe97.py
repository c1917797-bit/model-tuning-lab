"""Independent S97 diagnostic. Keep original results and all live state writes."""
from hashlib import sha256
from pathlib import Path
import json
import tap69

PARENT = "8bb7bdc2ac9d59e54a1a244242956fbd2f1067acd506613f35c03e93b0e0d28d"
ANCHOR = b"            answer=old(self,*a,**kw)"
CHANGED = b"""            if _os41.getenv("Q38_WEAVE_DIR") and _eligible97(ctx,rows):
                answer=_watch97(torch,self,where.parent,step+1,rows,lambda:old(self,*a,**kw))
            else:
                answer=old(self,*a,**kw)"""

LIVE = b'''
_open97=set()


def _eligible97(ctx,rows):
    return (bool(rows) and ctx.cudagraph_runtime_mode.name=="NONE" and
            not getattr(ctx,"capturing",False) and
            all(p>=32768 and q in (1,2) for _,p,q in rows) and any(q==1 for _,p,q in rows))


def _heads97(t,op,kw):
    q=kw["query"]
    return t.cat([op(**dict(kw,query=q[:,i:i+1,:].contiguous(),num_heads=1))[0]
                  for i in range(6)],dim=1)


def _score69(t,op,kw,layer,rows,calls):
    # All four calls receive the complete ragged sequence. No new cache update.
    q=kw["query"]
    n=len(rows)
    abi=dict(input_layout="TND",sparse_mode=3,num_heads=6,num_key_value_heads=1,
             block_size=128,scale=0.0625)
    native=op(**kw)
    if not (all(kw.get(k)==v for k,v in abi.items()) and q.dtype==t.bfloat16 and
            tuple(q.shape)==(2*n-1,6,256) and tuple(native[0].shape)==tuple(q.shape) and
            list(kw["actual_seq_lengths"])==list(range(2,2*n,2))+[2*n-1] and
            list(kw["actual_seq_lengths_kv"])==[p+w for _,p,w in rows]):
        calls.append((layer,None))
        return native
    # ABBA. Only A0 is returned. Consume the same KV, mask and block table
    # before the adapter commits its output. Never execute a layer twice.
    a=native[0].clone()
    b=_heads97(t,op,kw)
    c=_heads97(t,op,kw)
    d=op(**kw)[0]
    calls.append((layer,(a,b,c,d,q.clone())))
    return native


def _check97(t,layer,four):
    if four is None:
        return dict(layer=layer,skipped=True)
    import numpy as np
    # Run after the last clock. Compare bits including zero sign, reject nonfinite.
    v=[_bits69(t,x) for x in four]
    doc=dict(layer=layer,rows=[[_sha41(r).hexdigest() for r in x] for x in v])
    for name,i,j in [("AA",0,3),("AB",0,1),("BB",1,2),("DC",3,2)]:
        diff=v[i]!=v[j]
        loc=np.argwhere(diff)
        doc[name]=dict(count=len(loc),first=loc[0].tolist() if len(loc) else None)
    return doc


def _watch97(t,runner,root,step,rows,call):
    from time import perf_counter_ns
    from contextlib import ExitStack
    from tw_capture import physical,sha
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    from vllm_ascend.ops import gdn
    if backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model:
        return call()
    layers=getattr(runner.model,"language_model",runner.model).model.layers
    rank=t.distributed.get_rank()
    widths=[q for _,_,q in rows]
    shadow=(len(rows)>1 and widths==[2]*(len(rows)-1)+[1])
    _need41(len(layers)==64 and physical(rank)==rank+2 and t.npu.current_device()==rank
            and not t.npu.is_current_stream_capturing(),"S97 target")
    marks=[]
    calls=[]
    stream=t.npu.current_stream()
    def mark(i,name):
        evt=t.npu.Event(enable_timing=True)
        evt.record(stream)
        marks.append((i,name,evt,perf_counter_ns()))
    with ExitStack() as stack:
        def bind(obj,key,fn):
            if key in vars(obj):
                stack.callback(setattr,obj,key,vars(obj)[key])
            else:
                stack.callback(delattr,obj,key)
            setattr(obj,key,fn)
        def timed(obj,key,i,label):
            fn=getattr(obj,key)
            def run(*a,**kw):
                mark(i,label+"0")
                result=fn(*a,**kw)
                mark(i,label+"1")
                return result
            bind(obj,key,run)
        for i,layer in enumerate(layers):
            if i%4!=3:
                mod=layer.linear_attn
                timed(mod,"forward",i,"G")
                timed(mod,"_forward_core",i,"C")
            else:
                impl=layer.self_attn.attn.impl
                if shadow:
                    bind(impl,"forward_fused_infer_attention",
                         _bind69(t,backend,device_op.torch_npu,impl,i,rows,calls))
                timed(impl,"forward",i,"F")
        mark(-1,"M0")
        result=call()
        mark(-1,"M1")
    _need41(t.npu.current_stream()==stream,"S97 stream")
    marks[-1][2].synchronize()
    pairs=[]
    for a,b in zip(marks,marks[1:]):
        pairs.append([a[0],a[1],b[0],b[1],a[2].elapsed_time(b[2])*1000,(b[3]-a[3])/1000])
    line=dict(rank=rank,step=step,pid=_os41.getpid(),widths=widths,shadow=shadow,
              layout=_sha41(_json41.dumps(rows,separators=(",",":")).encode()).hexdigest(),
              spans=pairs,us=marks[0][2].elapsed_time(marks[-1][2])*1000,
              host_us=(marks[-1][3]-marks[0][3])/1000,
              calls=[_check97(t,i,v) for i,v in calls])
    path=root/("split97-r%d.jsonl"%rank)
    with path.open("a" if rank in _open97 else "x") as f:
        print(_json41.dumps(line,separators=(",",":"),allow_nan=False),file=f)
    _open97.add(rank)
    return result
'''


def render(blob):
    if sha256(blob).hexdigest()!=PARENT or blob.count(ANCHOR)!=1:
        raise ValueError("S60 drift")
    src=tap69.LIVE
    bits=src[src.index(b"def _bits69"):src.index(b"def _rows69")]
    adapter=src[src.index(b"def _private69"):src.index(b"def _run69")]
    if adapter.count(b"m.num_actual_tokens==25")!=1:
        raise ValueError("S69 drift")
    adapter=adapter.replace(b"m.num_actual_tokens==25",b"m.num_actual_tokens==2*len(rows)-1")
    out=blob.replace(ANCHOR,CHANGED)+b"\n"+bits+adapter+LIVE
    compile(out,"<S97>","exec")
    return out


def read(root):
    return [sha256((root/("split97-r%d.jsonl"%r)).read_bytes()).hexdigest() for r in range(4)]
