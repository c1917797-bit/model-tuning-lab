"""Appended to the sealed Q64 projection observer on the two native paths.

No response input, selected rows only. ALIGN24 maps four prompt hashes to
diagnostic request labels. The collector does not return tensors to the client.
"""
from types import FunctionType as _Func24, MethodType as _Method24


def _list24(value):
    if hasattr(value,"detach"):
        value=value.detach().cpu().reshape(-1).tolist()
    return [int(x) for x in value]


def _snapshot24(t,value,cells=False):
    """Hash bytes in logical order. Store no original tensor."""
    x=value.detach().cpu().contiguous()
    _need23(bool(t.isfinite(x).all()),"nonfinite boundary")
    raw=memoryview(x.view(t.uint8).numpy()).cast("B")
    out=dict(dtype=str(x.dtype),shape=list(x.shape),sha=_sha23(raw).hexdigest())
    if cells:
        size=len(raw)//len(x)
        out["grid"]=[_sha23(raw[i:i+64*size]).hexdigest()
                     for i in range(0,len(raw),64*size)]
    return out


class _Watch24:
    def __init__(self,t,layer,rows,layout):
        self.t,self.layer,self.rows,self.layout=t,layer,rows,layout
        self.calls=0
        self.prefills=[j for j,(_,start,q) in enumerate(layout) if start<LENGTH23 and q>2]

    def put(self,r,name,value,cells=True):
        _need23(name not in r["data"] and (not cells or len(value)==r["q"]),name+" coverage")
        r["data"][name]=_snapshot24(self.t,value,cells)

    def cut(self,r,starts):
        j=self.prefills.index(r["slot"])
        _need23(len(starts)==1+len(self.prefills) and starts[0]==0 and
                starts[j+1]-starts[j]==r["q"],"prefill offsets")
        return j,slice(starts[j],starts[j+1])

    def conv(self,orig,*args,**kw):
        starts=_list24(kw["query_start_loc"])
        slots=_list24(kw["cache_indices"])
        states=kw["conv_states"]
        for r in self.rows:
            j,s=self.cut(r,starts)
            slot=slots[j]
            _need23(slot>=0 and 0<=slot<len(states),"conv slot")
            r["conv_slot"]=slot
            r["conv_offset"]=s.start
            self.put(r,"conv_input",args[0][s])
            if r["start"]:
                self.put(r,"conv_in_state",states[slot,:3],False)
        y=orig(*args,**kw)
        for r in self.rows:
            self.put(r,"conv_out_state",states[r["conv_slot"],:3],False)
        return y

    def fused(self,op,q,k,v,g,beta,*a,**kw):
        _need23(kw["chunk_size"]==64 and kw["layout"]=="BNSD" and
                not kw["use_qk_l2norm_in_kernel"] and kw["output_final_state"],"kernel ABI")
        starts=_list24(kw["cu_seqlens"])
        for r in self.rows:
            j,s=self.cut(r,starts)
            for name,x in (("unit_q",q),("unit_k",k)):
                self.put(r,name,x[0,:,s].transpose(0,1))
            self.put(r,"kernel_initial",kw["initial_state"][j].transpose(-1,-2),False)
        return op(q,k,v,g,beta,*a,**kw)

    def fla(self,orig,**kw):
        starts=_list24(kw["prebuilt_meta"].cu_seqlens_host)
        for r in self.rows:
            j,s=self.cut(r,starts)
            r["fla_offset"]=s.start
            for name in ("q","k","v","g","beta"):
                self.put(r,name,kw[name][0,s])
            self.put(r,"initial",kw["initial_state"][j],False)
        kernel=kw["fused_fwd"]
        kw["fused_fwd"]=lambda *a,**b:self.fused(kernel,*a,**b)
        out,last=orig(**kw)
        for r in self.rows:
            j,s=self.cut(r,starts)
            self.put(r,"fla_out",out[0,s])
            self.put(r,"final",last[j],False)
        return out,last

    def invoke(self,call):
        from tw_capture import View
        layer=self.layer
        original=layer._forward_core
        fn=original.__func__
        ns=fn.__globals__
        device=ns["DeviceOperator"]
        wrapped=View(device,fla_gdn_prefill=lambda **kw:self.fla(device.fla_gdn_prefill,**kw))
        mod=dict(ns,DeviceOperator=wrapped,
                 causal_conv1d_fn=lambda *a,**kw:self.conv(ns["causal_conv1d_fn"],*a,**kw))
        body=_Func24(fn.__code__,mod,fn.__name__,fn.__defaults__,fn.__closure__)
        def core(obj,mixed_qkv,b,a,core_attn_out):
            self.calls+=1
            _need23(obj is layer and self.calls==1,"unexpected layer call")
            meta=ns["get_forward_context"]().attn_metadata[obj.prefix]
            slots=_list24(meta.prefill_state_indices)
            starts=_list24(meta.prefill_query_start_loc)
            flags=_list24(meta.prefill_has_initial_state)
            for r in self.rows:
                j,_=self.cut(r,starts)
                r.update(ssm_slot=slots[j],has_initial=bool(flags[j]))
                _need23(0<=slots[j]<len(obj.kv_cache[1]) and
                        r["has_initial"]==bool(r["start"]),"SSM slot or validity")
                s=slice(r["offset"],r["offset"]+r["q"])
                for key,value in (("qkv",mixed_qkv),("b",b),("a",a)):
                    self.put(r,key,value[s])
            ans=body(obj,mixed_qkv,b,a,core_attn_out)
            for r in self.rows:
                s=slice(r["offset"],r["offset"]+r["q"])
                self.put(r,"core",core_attn_out[s])
                self.put(r,"written",obj.kv_cache[1][r["ssm_slot"]],False)
            return ans
        _need23("_forward_core" not in vars(layer),"preexisting override")
        old_gemm=_Frame23.gemm
        def gemm(frame,op,*a,**kw):
            weight=a[1] if len(a)>1 else kw["weight"]
            ptr=weight.data_ptr()
            out=old_gemm(frame,op,*a,**kw)
            if ptr in (frame.weight,layer.in_proj_qkvz.weight.data_ptr(),layer.in_proj_ba.weight.data_ptr()):
                for r in self.rows:
                    s=slice(r["offset"],r["offset"]+r["q"])
                    if ptr==frame.weight:
                        self.put(r,"o_input",(a[0] if a else kw["input"])[s])
                    elif ptr==layer.in_proj_qkvz.weight.data_ptr():
                        self.put(r,"norm_in",(a[0] if a else kw["input"])[s])
                        self.put(r,"z",out[s,-1536:])
                    else:
                        self.put(r,"ba",out[s])
            return out
        object.__setattr__(layer,"_forward_core",_Method24(core,layer))
        _Frame23.gemm=gemm
        try:
            ans=call()
        finally:
            _Frame23.gemm=old_gemm
            object.__delattr__(layer,"_forward_core")
        _need23(self.calls==1 and all("final" in v["data"] for v in self.rows),"missing GDN")
        return ans


def _install24():
    if not _os23.getenv("Q38_OBSERVE"):
        return
    import torch,torch_npu
    from tw_capture import sha,physical
    from vllm.distributed import get_tp_group
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old=NPUModelRunner._model_forward
    if getattr(old,"_state24",False):
        return
    _need23(getattr(old,"_projection23",False) and not _os23.getenv("Q38_WEAVE_DIR"),"native only")
    keys={}
    directory=_Path23(_os23.environ["Q38_OBSERVE"]).parent/"state24"
    stream=None
    @_wrap23(old)
    def forward(self,*args,**kw):
        nonlocal stream
        def call():
            return old(self,*args,**kw)
        b=self.input_batch
        ids=list(b.req_ids)
        if not ids or torch.npu.is_current_stream_capturing():
            return call()
        starts=[int(v) for v in b.num_computed_tokens_cpu[:len(ids)]]
        if min(starts)>=LENGTH23:
            return call()
        q=self.query_start_loc.np
        layout=[]
        rows=[]
        for i,rid in enumerate(ids):
            if rid not in keys:
                prompt=getattr(self.requests.get(rid),"prompt_token_ids",None)
                if prompt is None or len(prompt)!=LENGTH23:
                    return call()
                keys[rid]=digest(prompt)
            key=keys[rid]
            n=int(q[i+1]-q[i])
            layout.append([key,starts[i],n])
            if key in ALIGN24 and starts[i]<LENGTH23:
                rows.append(dict(key=ALIGN24[key],slot=i,start=starts[i],offset=int(q[i]),q=n,data={}))
        if not rows:
            return call()
        layers=getattr(self.model,"language_model",self.model).model.layers
        if stream is None:
            rank=get_tp_group().rank_in_group
            _need23(physical(rank)==rank+2,"state mapping")
            directory.mkdir(mode=0o700,parents=False,exist_ok=True)
            _need23(not directory.is_symlink() and not directory.stat().st_mode & 0o077,"trace permissions")
            stream=(directory/f"rank-{rank}.jsonl").open("x",encoding="utf-8",buffering=1)
            ba={}
            for num in (4,20):
                w=layers[num].linear_attn.in_proj_ba.weight
                ba[str(num)]=dict(format=int(torch_npu.get_npu_format(w)),**_snapshot24(torch,w))
            print(_json23.dumps(dict(source=sha(__file__),rank=rank,pid=_os23.getpid(),
                  physical=rank+2,layer=0,ba=ba)),file=stream)
        ans=_Watch24(torch,layers[0].linear_attn,rows,layout).invoke(call)
        print(_json23.dumps(dict(layout=_fingerprint23(layout),rows=rows),separators=(",",":")),file=stream)
        return ans
    forward._state24=True
    NPUModelRunner._model_forward=forward


_previous24=register
def register():
    _previous24()
    _install24()
