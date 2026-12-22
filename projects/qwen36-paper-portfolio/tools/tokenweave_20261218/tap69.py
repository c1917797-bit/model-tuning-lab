"""S69. Observe actual eager Q32 FIA calls at layers 3 and 11 of the target.

Apply render() to the already rendered S64 cache41_probe.py. The added
worker code uses the existing CPU digest convention. Instrumentation may
synchronize the stream. No timing credit or claims of kernel-internal reads.
"""
from hashlib import sha256


S64 = "de3f5f4e2f21d57c70d48eeaee1492cca134771ba633c246bd58f27ac2a90cd0"

LIVE = b'''
_LAYERS69=(3,11)
_FIELDS69=("query","key","value","atten_mask","block_table")
_LENGTHS69=list(range(2,25,2))+[25]


def _select69(ctx,rows):
    return (len(rows)==13 and [q for _,_,q in rows]==[2]*12+[1] and
            all(32768<=p<32768+511 for _,p,_ in rows) and
            ctx.cudagraph_runtime_mode.name=="NONE" and not getattr(ctx,"capturing",False))


def _version69(x):
    try:
        return int(x._version)
    except RuntimeError as exc:
        if "version counter" not in str(exc).lower():
            raise
        return None


def _binding69(fields):
    return tuple((id(x),x.data_ptr(),x.storage_offset(),tuple(x.shape),tuple(x.stride()),
                  x.dtype,x.device) for x in fields)


def _bits69(t,x):
    import numpy as np
    host=x.detach().cpu().contiguous()
    _need41(host.dtype==t.bfloat16,"tap69 BF16")
    bits=host.view(t.int16).numpy().view(np.uint16)
    for begin in range(0,len(bits),2048):
        _need41(not np.any((bits[begin:begin+2048]&0x7f80)==0x7f80),"tap69 nonfinite")
    return bits


def _rows69(t,x):
    _need41(tuple(x.shape)==(25,6,256),"tap69 Q or score")
    return [_sha41(row).hexdigest() for row in _bits69(t,x)]


def _kv69(t,x,ids,n,width):
    # Bounded by one request and one operand. Keep the actual page stride.
    # Exclude unused rows of the last page from the host copy and digest.
    flat=x.detach().view(len(x),128,256)
    _need41(flat.stride()[1:]==(256,1) and flat.stride(0)>=128*256
            and len(ids)==(n+127)//128 and n>=width and width in (1,2),"tap69 page geometry")
    raw=_bits69(t,flat.index_select(0,ids).reshape(-1,256)[:n])
    _need41(raw.shape==(n,256),"tap69 logical KV")
    return dict(history=_sha41(raw[:n-width]).hexdigest(),
                target=_sha41(raw[n-width]).hexdigest(),
                draft=_sha41(raw[-1]).hexdigest() if width==2 else None)


def _score69(t,op,kw,layer,rows,calls):
    _need41(len(calls)<len(_LAYERS69) and layer==_LAYERS69[len(calls)] and
            not t.npu.is_current_stream_capturing(),"tap69 order or capture")
    fields=tuple(kw[name] for name in _FIELDS69)
    q,k,v,mask,table=fields
    stream=t.npu.current_stream()
    signature=_binding69(fields)
    versions=[[_version69(x) for x in fields]]
    abi=dict(input_layout="TND",sparse_mode=3,num_heads=6,num_key_value_heads=1,
             block_size=128,scale=0.0625)
    lens=[int(x) for x in kw["actual_seq_lengths"]]
    kv=[int(x) for x in kw["actual_seq_lengths_kv"]]
    _need41(set(kw)==set(_FIELDS69)|set(abi)|{"actual_seq_lengths","actual_seq_lengths_kv"}
            and all(kw[name]==value for name,value in abi.items()) and lens==_LENGTHS69
            and kv==[p+w for _,p,w in rows] and k.shape==v.shape and
            tuple(k.shape[1:]) in ((128,256),(1,128,256),(128,1,256)) and
            q.dtype==k.dtype==v.dtype==t.bfloat16 and all(z.device==q.device for z in fields)
            and mask.dtype in (t.bool,t.uint8,t.int8) and tuple(mask.shape)==(2048,2048)
            and table.dtype in (t.int32,t.int64) and table.ndim==2 and len(table)>=13
            and table.shape[1]*128>=max(kv),"tap69 FIA ABI")
    queries=_rows69(t,q)
    mask_digest=_sha41(mask.detach().cpu().contiguous().numpy()).hexdigest()
    tables=table[:13,:(max(kv)+127)//128].detach().cpu().contiguous()
    slots=[]
    for j,(_,p,width) in enumerate(rows):
        n=kv[j]
        active=tables[j,:(n+127)//128]
        pages=active.tolist()
        _need41(len(pages)==len(set(pages)) and min(pages)>=0 and max(pages)<len(k),
                "tap69 KV table")
        ids=active.to(device=q.device,dtype=t.int64)
        slots.append(dict(slot=j,first=2*j,width=width,n=n,
                          key=_kv69(t,k,ids,n,width),value=_kv69(t,v,ids,n,width),
                          query=queries[2*j:2*j+width],table=_sha41(active.numpy()).hexdigest()))
    versions.append([_version69(x) for x in fields])
    _need41(t.npu.current_stream()==stream and _binding69(fields)==signature
            and not t.npu.is_current_stream_capturing(),"tap69 FIA entry")
    result=op(**kw)
    _need41(len(result)==2 and result[0].device==q.device and
            t.npu.current_stream()==stream,"tap69 score stream")
    scores=_rows69(t,result[0])
    versions.append([_version69(x) for x in fields])
    _need41(t.npu.current_stream()==stream and _binding69(fields)==signature,
            "tap69 FIA output or operands")
    for slot in slots:
        j=slot["first"]
        slot["score"]=scores[j:j+slot["width"]]
    calls.append(dict(**abi,layer=layer,score_calls=1,same_stream=True,operands_bound=True,
                      returned_original=True,actual_seq_lengths=lens,actual_seq_lengths_kv=kv,
                      mask=mask_digest,mask_dtype=str(mask.dtype),mask_shape=list(mask.shape),
                      table_dtype=str(table.dtype),table_shape=list(table.shape),
                      versions=versions,slots=slots))
    return result


def _private69(fn,**bindings):
    # Preserve the installed adapter, including every .contiguous() operation.
    from types import FunctionType,MethodType
    obj=getattr(fn,"__self__",None)
    base=getattr(fn,"__func__",fn)
    _need41(all(k in base.__globals__ and k in base.__code__.co_names
                for k in bindings),"tap69 adapter")
    new=FunctionType(base.__code__,dict(base.__globals__,**bindings),base.__name__,
                     base.__defaults__,base.__closure__)
    new.__kwdefaults__=base.__kwdefaults__
    return MethodType(new,obj) if obj is not None else new


def _bind69(t,backend,tn,impl,layer,rows,calls):
    from functools import wraps
    from tw_capture import View
    original=impl.forward_fused_infer_attention
    base=backend.DeviceOperator
    def score(**kwargs):
        return _score69(t,tn.npu_fused_infer_attention_score,kwargs,layer,rows,calls)
    adapter=_private69(base.npu_fused_infer_attention_score,
                       torch_npu=View(tn,npu_fused_infer_attention_score=score))
    local=_private69(original,DeviceOperator=View(base,npu_fused_infer_attention_score=adapter))
    @wraps(original)
    def call(query,key,value,attn_metadata,output,kv_cache=None):
        m=attn_metadata
        _need41(not backend._EXTRA_CTX.capturing and not backend._EXTRA_CTX.is_draft_model
                and not t.npu.is_current_stream_capturing() and query.device.type=="npu"
                and query.device.index==t.npu.current_device()
                and m.num_actual_tokens==25 and m.causal and not m.num_prefills
                and impl._layer_name=="language_model.model.layers.%d.self_attn.attn"%layer
                and impl.sinks is None and impl.sliding_window is None and not impl.enable_c8_quant
                and not impl.pcp_enabled and impl.kv_sharing_target_layer_name is None,
                "tap69 unexpected attention path")
        before=len(calls)
        result=local(query,key,value,attn_metadata,output,kv_cache)
        _need41(len(calls)==before+1,"tap69 missing dispatch")
        return result
    return call


def _run69(t,runner,rows,original):
    from importlib.metadata import version
    from tw_capture import sha
    from vllm import forward_context
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    if backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model:
        return original(),None
    _need41(sha(backend.__file__)=="bea4e410f797557e29cedbb495024147606e74b0e056d725194760ca69296eba"
            and sha(device_op.__file__)=="f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9"
            and sha(forward_context.__file__)=="cc1473477dcc7b762c3901b25cc7bf35c06a2c42f193136fed553abf6fe33f0e"
            and all(version(p).split("+")[0]=="0.30.0" for p in ("vllm","vllm-ascend"))
            and version("torch-npu")=="2.10.0.post7"
            and backend.DeviceOperator is device_op.BaseDeviceAdaptor
            and not backend.envs_vllm.VLLM_BATCH_INVARIANT
            and not backend.get_current_hardware_profile().supports(
                backend.HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT),"tap69 stack")
    spec=getattr(runner,"speculative_config",None)
    if spec is None:
        spec=getattr(getattr(runner,"vllm_config",None),"speculative_config",None)
    layers=getattr(runner.model,"language_model",runner.model).model.layers
    _need41(len(layers)==64 and getattr(spec,"num_speculative_tokens",None)==1
            and getattr(spec,"method",None) in ("mtp","qwen3_5_mtp")
            and all(int(runner.input_batch.num_prompt_tokens[i])==32768 for i in range(13)),
            "tap69 MTP1")
    calls=[]
    patched=[]
    # Only the two target instances for this forward. No class, FX, graph,
    # DeviceOperator or torch_npu mutation. Never replay a failing call.
    try:
        for i in _LAYERS69:
            impl=layers[i].self_attn.attn.impl
            _need41(type(impl) is backend.AscendAttentionBackendImpl
                    and "forward_fused_infer_attention" not in vars(impl),"tap69 owner")
            call=_bind69(t,backend,device_op.torch_npu,impl,i,rows,calls)
            impl.forward_fused_infer_attention=call
            patched.append(impl)
        answer=original()
    finally:
        for impl in reversed(patched):
            del impl.forward_fused_infer_attention
    _need41([z["layer"] for z in calls]==list(_LAYERS69),"tap69 incomplete")
    return answer,calls


def _write69(stream,where,header,step,layout,mode,replay,calls):
    _need41((mode,replay)==("NONE",0) and [z["layer"] for z in calls]==list(_LAYERS69),
            "tap69 wrong mode or coverage")
    if stream is None:
        folder=where.parent/"q38_tap69"
        folder.mkdir(mode=0o700,parents=False,exist_ok=True)
        _need41(not folder.is_symlink() and not folder.stat().st_mode & 0o077,"tap69 directory")
        path=folder/("rank-%d.jsonl"%header["rank"])
        fd=_os41.open(path,_os41.O_WRONLY|_os41.O_CREAT|_os41.O_EXCL,0o600)
        stream=_os41.fdopen(fd,"w",encoding="utf-8",buffering=1)
    record=dict(header,schema=69,step=step,layout=layout,mode=mode,replay=replay,calls=calls)
    print(_json41.dumps(record,separators=(",",":"),allow_nan=False),file=stream)
    return stream


'''


def render(probe: bytes) -> bytes:
    if type(probe) is not bytes or sha256(probe).hexdigest() != S64:
        raise ValueError("expected exact S64 generated Q32 cache probe")
    changes = (
        (b"def _install41():", LIVE+b"def _install41():"),
        (b"    stream=pool=stream64=header64=None", b"    stream=pool=stream64=header64=stream69=None"),
        (b"        nonlocal stream,pool,step,stream64,header64,seen32",
         b"        nonlocal stream,pool,step,stream64,header64,seen32,stream69"),
        (b"            answer=old(self,*a,**kw)",
         b"            tap69=None\n"
         b"            if _select69(ctx,rows):\n"
         b"                answer,tap69=_run69(torch,self,rows,lambda:old(self,*a,**kw))\n"
         b"            else:\n"
         b"                answer=old(self,*a,**kw)"),
        (b"        return answer\n    forward._cache41=True",
         b"        if tap69 is not None:\n"
         b"            stream69=_write69(stream69,where,header64,step,layout,mode,len(calls),tap69)\n"
         b"        return answer\n    forward._cache41=True"),
    )
    for before, after in changes:
        if probe.count(before) != 1:
            raise ValueError("unexpected S64 site")
        probe = probe.replace(before, after)
    compile(probe, "<cache41_probe.tap69>", "exec")
    return probe
