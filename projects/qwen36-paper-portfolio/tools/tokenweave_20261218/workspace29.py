"""Diagnostic only. Original v1 paged TND score with an explicit per-call
workspace on eager 13-request/25-token MTP decode. All other shapes bypass.
No timing credit. No retry, split, extra score, correction or score selection.
"""
import json
from repeat26 import d,w,check,ATTENTION,DEVICE

QLENS=list(range(2,25,2))+[25]
LAYERS=list(range(3,64,4))
LIVE=r'''
_before_ws29=register
_record_ws29=None


def _take_ws29():
    global _record_ws29
    x,_record_ws29=_record_ws29,None
    return x


def _private_ws29(fn,**bindings):
    # Bound classmethod, staticmethod or ordinary function. Preserve the
    # adapter's actual .contiguous() calls and all defaults and closures.
    from types import FunctionType,MethodType
    obj=getattr(fn,"__self__",None)
    base=getattr(fn,"__func__",fn)
    _check21(all(k in base.__globals__ and k in base.__code__.co_names
                 for k in bindings),"unrecognized workspace binding")
    new=FunctionType(base.__code__,dict(base.__globals__,**bindings),base.__name__,
                     base.__defaults__,base.__closure__)
    new.__kwdefaults__=base.__kwdefaults__
    return MethodType(new,obj) if obj is not None else new


def _out_ws29(t,tn,kw,layer,record):
    q,k,v=kw["query"],kw["key"],kw["value"]
    table,mask=kw["block_table"],kw["atten_mask"]
    kv=list(kw["actual_seq_lengths_kv"])
    _check21(set(kw)==set(("query","key","value","num_key_value_heads","num_heads","scale",
                          "atten_mask","block_table","input_layout","block_size",
                          "actual_seq_lengths","actual_seq_lengths_kv","sparse_mode"))
             and (kw["input_layout"],kw["sparse_mode"],kw["num_heads"],kw["num_key_value_heads"],
                  kw["block_size"],kw["scale"])==("TND",3,6,1,128,0.0625)
             and list(kw["actual_seq_lengths"])==_QLENS29 and kv==record["kv"]
             and tuple(q.shape)==(25,6,256) and k.shape==v.shape
             and tuple(k.shape[1:]) in ((128,256),(1,128,256),(128,1,256))
             and q.dtype==k.dtype==v.dtype==t.bfloat16 and mask.ndim==2
             and table.ndim==2 and len(table)>=13 and max(kv)<=table.shape[1]*128
             and all(x.device==q.device for x in (k,v,mask,table)),"workspace FIA geometry")
    _check21(layer==3+4*len(record["calls"]) and layer<64,"unexpected FIA call sequence")
    stream=t.npu.current_stream()
    # The query helper sizes workspace, it does not compute attention.
    ws=tn._npu_fused_infer_attention_score_get_max_workspace(**kw)
    dest=t.empty(q.shape,device=q.device,dtype=q.dtype)
    lse=t.empty(1,device=q.device,dtype=q.dtype)
    _check21(t.is_tensor(ws) and ws.numel()>0 and ws.is_contiguous()
             and ws.device==q.device,"empty or foreign workspace")
    def ptr(x):
        return x.untyped_storage().data_ptr()
    outputs={ptr(x) for x in (ws,dest,lse)}
    _check21(len(outputs)==3 and 0 not in outputs and
             not outputs.intersection(ptr(x) for x in (q,k,v,table,mask)),"workspace alias")
    addr=dest.data_ptr()
    result=tn.npu_fused_infer_attention_score.out(**kw,workspace=ws,out=[dest,lse])
    _check21(result[0].data_ptr()==dest.data_ptr()==addr and result[0].shape==q.shape
             and result[0].dtype==q.dtype and t.npu.current_stream()==stream,
             "workspace output or stream")
    record["calls"].append(dict(layer=layer,workspace_bytes=int(ws.numel()*ws.element_size()),
                                same_stream=True,score_calls=1,private=True))
    return result


def _bind_ws29(backend,tn,t,impl,layer,record):
    from tw_capture import View
    original=impl.forward_fused_infer_attention
    base=backend.DeviceOperator
    def score(**kwargs):
        return _out_ws29(t,tn,kwargs,layer,record)
    adapter=_private_ws29(base.npu_fused_infer_attention_score,
                          torch_npu=View(tn,npu_fused_infer_attention_score=score))
    local=_private_ws29(original,DeviceOperator=View(base,npu_fused_infer_attention_score=adapter))
    @wraps(original)
    def call(query,key,value,attn_metadata,output,kv_cache=None):
        m=attn_metadata
        _check21(not backend._EXTRA_CTX.capturing and not backend._EXTRA_CTX.is_draft_model
                 and not t.npu.is_current_stream_capturing() and query.device.type=="npu"
                 and m.num_actual_tokens==25 and m.causal and not m.num_prefills
                 and impl._layer_name=="language_model.model.layers.%d.self_attn.attn"%layer
                 and impl.sinks is None and impl.sliding_window is None and not impl.enable_c8_quant
                 and not impl.pcp_enabled and impl.kv_sharing_target_layer_name is None,
                 "nonstandard attention path")
        before=len(record["calls"])
        result=local(query,key,value,attn_metadata,output,kv_cache)
        _check21(len(record["calls"])==before+1,"missing workspace dispatch")
        return result
    return call


def _elig_ws29(runner):
    b=runner.input_batch
    if len(b.req_ids)!=13:
        return None
    q=runner.query_start_loc.np
    if [int(v) for v in q[:14]]!=[0]+_QLENS29:
        return None
    starts=[int(v) for v in b.num_computed_tokens_cpu[:13]]
    if any(v<int(b.num_prompt_tokens[i]) for i,v in enumerate(starts)):
        return None
    return starts


def register():
    _before_ws29()
    if not os.getenv("Q38_OBSERVE"):
        return
    from importlib.metadata import version
    from tw_capture import sha
    from vllm import forward_context
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    import torch
    old=NPUModelRunner._model_forward
    if getattr(old,"_ws29",False):
        return
    _check21(sha(backend.__file__)==_BACKEND29 and sha(device_op.__file__)==_DEVICE29
             and sha(forward_context.__file__)==_CTX29
             and all(version(p).split("+")[0]=="0.30.0" for p in ("vllm","vllm-ascend"))
             and version("torch-npu")=="2.10.0.post7"
             and backend.DeviceOperator is device_op.BaseDeviceAdaptor
             and not backend.envs_vllm.VLLM_BATCH_INVARIANT
             and not backend.get_current_hardware_profile().supports(
                 backend.HardwareCapability.CHUNKED_PREFILL_PHASE_SPLIT),"workspace stack")
    @wraps(old)
    def forward(self,*args,**kw):
        global _record_ws29
        starts=_elig_ws29(self)
        if starts is None or torch.npu.is_current_stream_capturing():
            return old(self,*args,**kw)
        ctx=forward_context.get_forward_context()
        mode=getattr(ctx,"cudagraph_runtime_mode",None)
        if (str(getattr(mode,"name",mode)).split(".")[-1]!="NONE" or getattr(ctx,"capturing",False)
                or backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model):
            return old(self,*args,**kw)
        _check21(_record_ws29 is None,"multiple workspace forwards")
        layers=getattr(self.model,"language_model",self.model).model.layers
        _check21(len(layers)==64,"workspace layers")
        record=dict(layout="TND",page=128,q=_QLENS29,kv=[v+1+(i<12) for i,v in enumerate(starts)],
                    mode="NONE",capturing=False,draft=False,calls=[])
        # Restrict the copies to the sixteen main-model attention instances.
        # Never replace torch_npu, device_op, backend.DeviceOperator or a shared class method.
        patched=[]
        try:
            for i in range(3,64,4):
                impl=layers[i].self_attn.attn.impl
                _check21(type(impl) is backend.AscendAttentionBackendImpl
                         and "forward_fused_infer_attention" not in vars(impl),"attention ownership")
                call=_bind_ws29(backend,device_op.torch_npu,torch,impl,i,record)
                impl.forward_fused_infer_attention=call
                patched.append(impl)
            result=old(self,*args,**kw)
        finally:
            for impl in reversed(patched):
                del impl.forward_fused_infer_attention
        _check21(len(record["calls"])==16,"incomplete workspace forward")
        _record_ws29=record
        return result
    forward._ws29=True
    NPUModelRunner._model_forward=forward
'''


def render(obs):
    check(b"witness29=" not in obs,"workspace excludes witness")
    body=w.free21.patch(obs,w.sha(obs),[
        ("trace26=_commit26(point26,results))",
         "trace26=_commit26(point26,results),workspace29=_take_ws29())")])
    data=(f"\n_BACKEND29={ATTENTION!r}\n_DEVICE29={DEVICE!r}\n"
          f"_CTX29={d.CONTEXT!r}\n_QLENS29={QLENS!r}\n")
    result=body+data.encode()+LIVE.encode()
    compile(result,"<tw_observe.workspace29>","exec")
    return result


def audit_frame(frame):
    rows=frame["rows"]
    eligible=(len(rows)==13 and all(start>=32768 for _,start,_,_ in rows)
              and [x[2:] for x in rows]==[[2,1]]*12+[[1,0]])
    item=frame["workspace29"]
    check((item is not None)==eligible,"missing or unexpected workspace hit")
    if item is None:
        return None
    check((item["layout"],item["page"],item["q"])==("TND",128,QLENS)
          and item["kv"]==[start+n for _,start,n,_ in rows] and item["mode"]=="NONE"
          and item["capturing"] is False and item["draft"] is False,"workspace geometry")
    calls=item["calls"]
    check([x["layer"] for x in calls]==LAYERS and all(x["private"] is True
          and type(x["workspace_bytes"]) is int and x["workspace_bytes"]>0
          and x["same_stream"] is True and type(x["score_calls"]) is int
          and x["score_calls"]==1 for x in calls),"workspace score coverage")
    return [x["workspace_bytes"] for x in calls]


def extract(ctx,owner,arm,rows):
    root=owner/("Aobs" if ctx.arm=="A" else "Bobs")/"q38_observe"
    check(len(rows)==512 and rows[505]["position"]==506 and rows[505]["step"]==824
          and (rows[505]["slot"],rows[505]["flat"])==(11,22)
          and d.OBS.fc.KEYS[22]=="request-20"
          and ctx.prompt==d.OBS.token_hash(ctx.prompts[22]),"workspace focus")
    ranks=[]
    for rank in range(4):
        path=root/f"sample-{rank}.jsonl"
        raw=w.blob(path)
        pin=arm["summary"]["trace_sha256"][path.name]
        check(w.sha(raw)==pin,"workspace receipt drift")
        head,*frames=[json.loads(line) for line in raw.splitlines()]
        check(head["rank"]==head["logical"]==rank and head["physical"]==rank+2 and
              head["source"]==ctx.rendered["tw_observe.py"],"workspace rank")
        hits=[]
        sizes=[]
        for i,x in enumerate(frames,1):
            check((x["step"],x["rank"])==(i,rank),"workspace frame")
            ws=audit_frame(x)
            if ws:
                sizes.extend(ws)
                hits.append(dict(step=i,kv=x["workspace29"]["kv"],
                                 min_bytes=min(ws),max_bytes=max(ws)))
        check(sizes and len(frames)>=824 and frames[823]["workspace29"] is not None
              and frames[823]["rows"][11]==[ctx.prompt,33272,2,1],"workspace target not covered")
        keys=[(h["step"],h["kv"]) for h in hits]
        if rank:
            check(keys==reference,"workspace rank alignment")
        else:
            reference=keys
        ranks.append(dict(rank=rank,physical=rank+2,sampler_sha256=pin,hits=hits,
                          score_calls=len(sizes),ws_bytes=[min(sizes),max(sizes)]))
    return dict(complete=True,layout="TND",q=QLENS,page=128,layers=LAYERS,ranks=ranks,
                score_calls=sum(x["score_calls"] for x in ranks),single_call_per_layer=True,
                steps=[step for step,_ in reference],timing_credit=False)
