"""Private, read-only score calls for the 823rd sample, never a cache writer."""
_prior_fx26=_attach_fx26


def _fia_controls26(t,op,kw,result,layer):
    q,b=kw["query"],kw["block_table"]
    _check21(set(kw)==set(("query","key","value","num_key_value_heads","num_heads","scale",
                          "atten_mask","block_table","input_layout","block_size",
                          "actual_seq_lengths","actual_seq_lengths_kv","sparse_mode")),"FIA ABI")
    _check21(kw["input_layout"]=="TND" and kw["sparse_mode"]==3 and
             kw["num_heads"]==6 and kw["num_key_value_heads"]==1 and
             list(kw["actual_seq_lengths"])==list(range(2,25,2))+[25] and
             len(kw["actual_seq_lengths_kv"])==13 and kw["actual_seq_lengths_kv"][11]==33247
             and b.ndim==2 and len(b)>=13 and tuple(q.shape)==(25,6,256)
             and q.dtype==t.bfloat16 and kw["atten_mask"].ndim==2,"FIA geometry")
    def snap(out,n):
        x=out[0]
        _check21(x.dtype==t.bfloat16 and tuple(x.shape)==(n,6,256),"result ABI")
        return x.detach().clone()
    outputs=[snap(result,25)]
    for _ in range(5):
        outputs.append(snap(op(**kw),25))
    # One different geometry is a sensitivity test. Never feed this result to the model.
    single=dict(kw,query=q[22:24],block_table=b[11:12],actual_seq_lengths=[2],
                actual_seq_lengths_kv=[33247])
    isolated=[snap(op(**single),2) for _ in range(2)]
    return layer,q[22:24].detach().clone(),outputs,isolated


def _fia_audit26(t,data):
    layer,q,outputs,isolated=data
    def host(x):
        r=x.cpu().contiguous()
        _check21(bool(t.isfinite(r).all()),"nonfinite FIA")
        return r
    def sha(x):
        return _digest22(x.contiguous().reshape(-1),t)["sha256"]
    xs=[host(x) for x in outputs]
    ys=[host(x) for x in isolated]
    def delta(a,b):
        different=a.view(t.int16)!=b.view(t.int16)
        counts=different.sum(dim=-1).tolist()
        return dict(total=sum(map(sum,counts)),target=counts[-3 if len(a)==25 else 0],
                    draft=counts[-2 if len(a)==25 else 1])
    return dict(layer=layer,query=sha(host(q)),target_pair=sha(xs[0][22:24]),
                full=[sha(x) for x in xs],single=[sha(y) for y in ys],
                repeats=[delta(xs[0],x) for x in xs[1:]],single_repeat=delta(*ys),
                geometry=delta(xs[0][22:24],ys[0]))


def _attach_fx26(stack,report,thread,t,runner):
    from tw_capture import sha,View
    from vllm_ascend.attention import attention_v1
    from vllm_ascend.device import device_op
    _check21(sha(attention_v1.__file__)==_ATTENTION26 and sha(device_op.__file__)==_DEVICE26,
             "FIA source")
    parent=_prior_fx26(stack,report,thread,t,runner)
    cls=attention_v1.AscendAttentionBackendImpl
    impl=cls.forward_fused_infer_attention
    tn=device_op.torch_npu
    op=tn.npu_fused_infer_attention_score
    cells=[]
    report["score_calls"]=[]
    layers=getattr(runner.model,"language_model",runner.model).model.layers
    bound={id(l.self_attn.attn.impl):i for i,l in enumerate(layers) if i%4==3}
    _check21(sorted(bound.values())==list(range(3,64,4)),"layers")
    @wraps(impl)
    def watch(self,*a,**kw):
        if _thread26()!=thread or id(self) not in bound or t.npu.is_current_stream_capturing():
            return impl(self,*a,**kw)
        layer=bound[id(self)]
        def fia(*args,**kwargs):
            result=op(*args,**kwargs)
            if _thread26()==thread and not t.npu.is_current_stream_capturing():
                try:
                    _check21(not args and len(cells)<16 and self._layer_name==
                             "language_model.model.layers.%d.self_attn.attn"%layer,"identity")
                    cells.append(_fia_controls26(t,op,kwargs,result,layer))
                except Exception as exc:
                    _error26(report,"score",exc)
            return result
        # The wrapper applies only to the caller module, not global torch_npu.
        with _replace26(device_op,"torch_npu",View(tn,npu_fused_infer_attention_score=fia)):
            return impl(self,*a,**kw)
    stack.enter_context(_replace26(cls,"forward_fused_infer_attention",watch))
    class Finish:
        def finish(self):
            parent.finish()
            report["score_calls"]=[_fia_audit26(t,x) for x in cells]
    return Finish()
