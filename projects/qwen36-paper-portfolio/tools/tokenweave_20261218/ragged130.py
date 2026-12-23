"""S130. Add a private eager-only v2 route to B38's existing model-forward guard.

render returns the new B-only tw_live.py. No extra module, forward hook,
traffic log, or device readback is needed. Optional receipts are source-level
instrumentation, omitted from the default generated implementation.
"""
from hashlib import sha256


PARENTS = {
    "dbb710d6f67b27c6bb2fa89802a474bcb3b0883a645f4cda03a3623d865b5e17",  # Q32
    "c4e35f336cbabc98eb58ef8f503f093b8ba85c97dea2c82abadbb1923fa5049d",  # Q64
}


LIVE = rb'''
def _copy130(fn, name, value):
    from types import FunctionType, MethodType
    obj=getattr(fn,"__self__",None)
    base=getattr(fn,"__func__",fn)
    code=getattr(base,"__code__",None)
    if code is None or name not in code.co_names or name not in base.__globals__:
        return None
    local=FunctionType(code,dict(base.__globals__,**{name:value}),base.__name__,
                       base.__defaults__,base.__closure__)
    local.__kwdefaults__=base.__kwdefaults__
    return MethodType(local,obj) if obj is not None else local


def _adapter130(t,backend,tn,ends,kv):
    from numbers import Integral
    from tw_capture import View
    base=backend.DeviceOperator
    v1=tn.npu_fused_infer_attention_score
    v2=getattr(tn,"npu_fused_infer_attention_score_v2",None)
    if not callable(v2) or v2 is v1:
        return None
    keys={"query","key","value","atten_mask","block_table","actual_seq_lengths",
          "actual_seq_lengths_kv","num_heads","num_key_value_heads","scale",
          "block_size","input_layout","sparse_mode"}
    def host_equal(seq,want):
        return (isinstance(seq,(list,tuple)) and len(seq)==len(want)
                and all(isinstance(v,Integral) and v==n for v,n in zip(seq,want)))
    def score(**kw):
        if (kw.keys()!=keys or not host_equal(kw["actual_seq_lengths"],ends)
                or not host_equal(kw["actual_seq_lengths_kv"],kv)
                or (kw["input_layout"],kw["num_heads"],kw["num_key_value_heads"],kw["scale"],
                    kw["block_size"],kw["sparse_mode"])!=("TND",6,1,0.0625,128,3)):
            return v1(**kw)
        q,k,v=kw["query"],kw["key"],kw["value"]
        mask,table=kw["atten_mask"],kw["block_table"]
        if not (all(t.is_tensor(x) for x in (q,k,v,mask,table))
                and q.device.type=="npu" and all(x.device==q.device for x in (k,v,mask,table))
                and q.dtype==k.dtype==v.dtype==t.bfloat16 and tuple(q.shape)==(ends[-1],6,256)
                and k.shape==v.shape and tuple(k.shape[1:]) in ((128,256),(1,128,256),(128,1,256))
                and mask.dtype in (t.bool,t.uint8,t.int8) and tuple(mask.shape)==(2048,2048)
                and table.dtype in (t.int32,t.int64) and table.ndim==2
                and len(table)>=len(ends) and table.shape[1]*128>=max(kv)):
            return v1(**kw)
        y,lse=v2(query=q,key=k,value=v,atten_mask=mask,block_table=table,
                  actual_seq_qlen=kw["actual_seq_lengths"],actual_seq_kvlen=kw["actual_seq_lengths_kv"],
                  block_size=128,num_query_heads=6,num_key_value_heads=1,softmax_scale=0.0625,
                  input_layout="TND",sparse_mode=3,inner_precise=0,pre_tokens=2147483647,
                  next_tokens=2147483647,learnable_sink=None,return_softmax_lse=True)
        if not (y.shape==q.shape and y.dtype==q.dtype and y.device==q.device
                and lse.dtype==t.float32 and lse.device==q.device and lse.numel()==6*ends[-1]):
            raise RuntimeError("unexpected v2 return ABI")
        return y,None
    adapter=_copy130(base.npu_fused_infer_attention_score,"torch_npu",
                     View(tn,npu_fused_infer_attention_score=score))
    if adapter is None:
        return None
    return _copy130(backend.AscendAttentionBackendImpl.forward_fused_infer_attention,
                    "DeviceOperator",View(base,npu_fused_infer_attention_score=adapter))


def _ragged130(runner,original,count,q,b):
    # The outer guard already excludes capture. Only CPU-side vLLM batch
    # arrays and static tensor descriptors are read here.
    if count<2 or int(q[0])!=0 or int(q[count])!=2*count-1:
        return original()
    ends=list(range(2,2*count,2))+[2*count-1]
    if any(int(q[i+1])!=end for i,end in enumerate(ends)):
        return original()
    starts=[int(b.num_computed_tokens_cpu[i]) for i in range(count)]
    if any(p<int(b.num_prompt_tokens[i]) for i,p in enumerate(starts)):
        return original()
    spec=getattr(runner,"speculative_config",None)
    if spec is None:
        spec=getattr(getattr(runner,"vllm_config",None),"speculative_config",None)
    if getattr(spec,"num_speculative_tokens",None)!=1 or getattr(spec,"method",None) not in ("mtp","qwen3_5_mtp"):
        return original()
    from vllm.forward_context import get_forward_context
    ctx=get_forward_context()
    if (getattr(getattr(ctx,"cudagraph_runtime_mode",None),"name",None)!="NONE"
            or getattr(ctx,"capturing",False) or not isinstance(ctx.attn_metadata,dict)):
        return original()
    import torch
    from types import MethodType
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    if (backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model
            or backend.DeviceOperator is not device_op.BaseDeviceAdaptor
            or backend.envs_vllm.VLLM_BATCH_INVARIANT):
        return original()
    model=getattr(runner.model,"language_model",runner.model)
    layers=model.model.layers
    if len(layers)!=64:
        return original()
    targets=[]
    for i in range(3,64,4):
        attn=layers[i].self_attn.attn
        impl=attn.impl
        meta=ctx.attn_metadata.get(attn.layer_name)
        if (type(impl) is not backend.AscendAttentionBackendImpl or meta is None
                or "forward_fused_infer_attention" in vars(impl)
                or not meta.causal or meta.num_prefills or meta.num_actual_tokens!=ends[-1]
                or impl.sinks is not None or impl.sliding_window is not None
                or impl.enable_c8_quant or impl.pcp_enabled or impl.kv_sharing_target_layer_name is not None):
            return original()
        targets.append(impl)
    kv=[p+(2 if i<count-1 else 1) for i,p in enumerate(starts)]
    fn=_adapter130(torch,backend,device_op.torch_npu,ends,kv)
    if fn is None:
        return original()
    bound=[]
    try:
        for impl in targets:
            impl.forward_fused_infer_attention=MethodType(fn,impl)
            bound.append(impl)
        answer=original()
    finally:
        for impl in reversed(bound):
            del impl.forward_fused_infer_attention
    return answer
'''


RECEIPT = rb'''
_hits130=0
_batches130=[]


def _record130(t,count,rows,delta):
    import atexit
    import json
    import os
    from pathlib import Path
    from hashlib import sha256
    rank=t.distributed.get_rank()
    pid=os.getpid()
    folder=Path(os.environ["Q38_WEAVE_DIR"]).parent
    def seal(name):
        dst=folder/(name+"-r%d.json"%rank)
        tmp=folder/(".%s.%d.tmp"%(dst.name,pid))
        body=dict(rank=rank,pid=pid,sha256=pin,steps=len(_batches130),calls=_hits130,batches=_batches130)
        fd=os.open(tmp,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600)
        try:
            with os.fdopen(fd,"w") as out:
                print(json.dumps(body,separators=(",",":"),allow_nan=False),file=out)
            os.link(tmp,dst)
        finally:
            tmp.unlink()
    first=delta==16 and not any(row[2]==16 for row in _batches130)
    start=not _batches130
    _batches130.append([count,rows,delta])
    if start or first:
        pin=sha256(Path(__file__).read_bytes()).hexdigest()
        if start:
            atexit.register(seal,"ragged130")
        if first:
            seal("ragged130-first")
'''


def _once(source,left,right):
    if source.count(left)!=1:
        raise ValueError("S130 incompatible insertion point")
    return source.replace(left,right)


def render(blob, *, receipt=False):
    """Render a B-only deployment, preserving B38's capture and mixed guards."""
    if type(blob) is not bytes or sha256(blob).hexdigest() not in PARENTS or type(receipt) is not bool:
        raise ValueError("S130 expected the pinned unmodified B38 source")
    anchor=b"        n=int(q[count])\n"
    guard=b"        if count<2 or torch.npu.is_current_stream_capturing():"
    if blob.count(guard)!=1 or blob.index(guard)>blob.index(anchor):
        raise ValueError("S130 missing capture guard")
    body=LIVE
    if receipt:
        body=_once(body,b"        return y,None",b"        global _hits130\n        _hits130+=1\n        return y,None")
        body=_once(body,b"    bound=[]",b"    before=_hits130\n    bound=[]")
        body=_once(body,b"    return answer",b"    _record130(torch,count,ends[-1],_hits130-before)\n    return answer")
        body+=RECEIPT
    out=_once(blob,anchor,anchor+b"        if n==2*count-1:\n            return _ragged130(self,original,count,q,b)\n")
    out+=b"\n"+body
    compile(out,"<B38 S130>","exec")
    return out
