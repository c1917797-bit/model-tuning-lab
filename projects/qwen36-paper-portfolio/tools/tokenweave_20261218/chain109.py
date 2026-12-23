"""S109 and S110. Observe the installed target, never issue a second KV write.

One complete ragged FX forward plus a fresh, stateless re-evaluation of
the attention-to-GDN projections after the model has returned. Intermediate
operands stay on their original host. Never steer execution with a reference.
"""
from hashlib import sha256
import fia110
import observe97
import tap69


LIVE=rb'''
_done109=set()


def _mode109(ctx,rows):
    if (ctx.cudagraph_runtime_mode.name!="NONE" or getattr(ctx,"capturing",False)
            or not _os41.getenv("Q38_WEAVE_DIR")):
        return None
    if (_select69(ctx,rows) and "chain" not in _done109):
        return "chain"
    decode=[w for _,p,w in rows if p>=32768]
    long=[w for _,p,w in rows if p<32768]
    if ("mixed" not in _done109 and decode and set(decode)=={2}
            and long==[7168] and 8<=len(decode)<=16):
        return "mixed"


def _local109(impl,score):
    from tw_capture import View
    from vllm_ascend.attention import attention_v1 as backend
    from vllm_ascend.device import device_op
    base=backend.DeviceOperator
    orig=impl.forward_fused_infer_attention
    tn=device_op.torch_npu
    def see(**kw):
        return score(tn.npu_fused_infer_attention_score,kw)
    adapter=_private69(base.npu_fused_infer_attention_score,
                       torch_npu=View(tn,npu_fused_infer_attention_score=see))
    return _private69(orig,DeviceOperator=View(base,npu_fused_infer_attention_score=adapter))


def _clone109(x):
    return x.detach().clone()


class _Chain109:
    def __init__(self,t,layers):
        from vllm.distributed import get_tp_group
        self.t,self.group=t,get_tp_group()
        self.blocks={}
        self.ptr={}
        self.ops={}
        self.fia={}
        self.pending=None
        self.order=[]
        for i in (3,11):
            a=layers[i].self_attn
            b=layers[i].mlp
            g=layers[i+1].linear_attn
            self.blocks[i]={}
            for label,obj in (("qkv",a.qkv_proj),("o",a.o_proj),("up",b.gate_up_proj),
                              ("down",b.down_proj),("qkvz",g.in_proj_qkvz),("ba",g.in_proj_ba)):
                self.ptr[obj.weight.data_ptr()]=(i,label)

    def save(self,i,key,x):
        _need41(key not in self.blocks[i] and len(x)>=25,"S109 boundary "+key)
        self.blocks[i][key]=_clone109(x)
        self.order.append((i,key))

    def remember(self,i,key,op,args,kw):
        self.ops[i,key]=(op,args[1:],kw)

    def gemm(self,op,*args,**kw):
        key=self.ptr.get(args[1].data_ptr())
        y=op(*args,**kw)
        if key is not None:
            i,label=key
            self.save(i,label+"_in",args[0])
            self.save(i,label,y)
            self.remember(i,label,op,args,kw)
            if label in ("o","down"):
                self.pending=(i,label,y.data_ptr(),"reduce")
        return y

    def reduce(self,op,*args,**kw):
        if self.pending is None:
            return op(*args,**kw)
        i,label,ptr,phase=self.pending
        x=args[0]
        _need41(phase=="reduce" and x.data_ptr()==ptr and
                (args[1] if len(args)>1 else kw["group_name"])==self.group.unique_name,"S109 SUM")
        self.save(i,label+"_local",x)
        out=op(*args,**kw)
        self.save(i,label+"_sum",out)
        self.remember(i,label+"_sum",op,args,kw)
        self.pending=(i,label,out.data_ptr(),"norm")
        return out

    def norm(self,op,*args,**kw):
        if self.pending is None:
            return op(*args,**kw)
        i,label,ptr,phase=self.pending
        _need41(phase=="norm" and args[0].data_ptr()==ptr,"S109 norm")
        self.save(i,label+"_res",args[1])
        out=op(*args,**kw)
        self.save(i,label+"_norm",out[0])
        self.save(i,label+"_skip",out[2])
        self.ops[i,label+"_norm"]=(op,args[2:],kw)
        self.pending=(i,label,None,"activation") if label=="o" else None
        return out

    def swiglu(self,op,*args,**kw):
        y=op(*args,**kw)
        if self.pending is not None:
            i,label,_,phase=self.pending
            _need41(label=="o" and phase=="activation","S109 SwiGLU")
            self.save(i,"activation",y)
            self.remember(i,"activation",op,args,kw)
            self.pending=None
        return y

    def core(self,i,fn):
        def run(*args,**kw):
            for j,name in enumerate(("mixed_qkv","b","a")):
                self.save(i,"next_"+name,args[j] if len(args)>j else kw[name])
            return fn(*args,**kw)
        return run

    def see(self,i):
        def call(op,kw):
            # Preserve the unmodified first result before any additional FIA.
            result=op(**kw)
            _need41(i not in self.fia and result[0].shape==(25,6,256)
                    and list(kw["actual_seq_lengths"])==_LENGTHS69,"S109 FIA")
            self.save(i,"query",kw["query"])
            self.save(i,"score",result[0])
            held=dict(kw,query=self.blocks[i]["query"],block_table=_clone109(kw["block_table"]),
                      atten_mask=_clone109(kw["atten_mask"]))
            self.fia[i]=op,held
            return result
        return call

    def after(self,i,score):
        t=self.t
        v=self.blocks[i]
        n=len(v["qkv"])
        gate=v["qkv"][:,:3072].reshape(n,6,512)[:,:,256:].reshape(n,1536)
        o_in=score.reshape(25,-1)*t.sigmoid(gate[:25])
        if n>25:
            o_in=t.cat((o_in,v["o_in"][25:]),0)
        data={"score":score,"o_in":o_in}
        def go(label,*args):
            op,tail,kw=self.ops[i,label]
            out=op(*args,*tail,**kw)
            if label.endswith("_norm"):
                data[label]=out[0]
                data[label[:-4]+"skip"]=out[2]
            else:
                data[label]=out.clone()
            return out
        # Same group, full live rows, no resampling or stateful operator.
        for projection in ("o","down"):
            x=o_in if projection=="o" else act
            local=go(projection,x)
            data[projection+"_local"]=local.clone()
            total=go(projection+"_sum",local)
            skip=v["o_res"].clone() if projection=="o" else res
            norm,_,res=go(projection+"_norm",total,skip)
            if projection=="o":
                act=go("activation",go("up",norm))
        z=go("qkvz",norm)
        go("ba",norm)
        if v["next_mixed_qkv"].shape[-1]==2560 and z.shape[-1]==4096:
            data["next_mixed_qkv"]=z[:,:2560]
        return data


def _snap109(t,x):
    buf=x[:25].detach().cpu().contiguous()
    _need41(len(buf)==25 and bool(t.isfinite(buf).all()),"S109 finite")
    return [_sha41(row).hexdigest() for row in buf.view(t.uint8).numpy()]


def _difference109(a,b):
    _need41(len(a)==len(b)==25,"S109 rows")
    return [j for j,(u,v) in enumerate(zip(a,b)) if u!=v]


def _detail109(t,probe,i,rows,ready):
    v=probe.blocks[i]
    snap={k:_snap109(t,x) for k,x in v.items()}
    row=dict(layer=i,snap=snap,slots=[],replay=[])
    if i not in probe.fia:
        return row
    op,kw=probe.fia[i]
    _need41(kw["block_size"]==128 and list(kw["actual_seq_lengths_kv"])==[p+w for _,p,w in rows],
            "S109 active pages")
    row["mask"]=_sha41(kw["atten_mask"].cpu().contiguous().numpy()).hexdigest()
    for j,(_,p,w) in enumerate(rows):
        n=p+w
        active=kw["block_table"][j,:(n+127)//128].cpu().contiguous()
        pages=active.tolist()
        _need41(min(pages)>=0 and max(pages)<len(kw["key"]) and len(set(pages))==len(pages),
                "S109 table")
        ids=active.to(device=kw["key"].device,dtype=t.int64)
        row["slots"].append(dict(slot=j,first=2*j,width=w,n=n,
               table=_sha41(active.numpy()).hexdigest(),key=_kv69(t,kw["key"],ids,n,w),
               value=_kv69(t,kw["value"],ids,n,w),query=snap["query"][2*j:2*j+w],
               score=snap["score"][2*j:2*j+w]))
    for trial in range(3):
        score=v["score"] if trial==0 else _clone109(op(**kw)[0])
        data=probe.after(i,score) if ready else {"score":score}
        row["replay"].append({k:_difference109(snap[k],_snap109(t,x)) for k,x in data.items()})
    return row


def _run109(t,runner,root,step,rows,kind,call):
    from contextlib import ExitStack
    from threading import get_ident
    from tw_capture import physical,sha
    import tw_live
    from vllm_ascend.attention import attention_v1 as backend
    if backend._EXTRA_CTX.capturing or backend._EXTRA_CTX.is_draft_model:
        return call()
    layers=getattr(runner.model,"language_model",runner.model).model.layers
    rank=t.distributed.get_rank()
    _need41(len(layers)==64 and physical(rank)==rank+2 and t.npu.current_device()==rank
            and not t.npu.is_current_stream_capturing(),"S109 target")
    line=dict(rank=rank,step=step,kind=kind,pid=_os41.getpid(),plugin=sha(tw_live.__file__),
              layout=_sha41(_json41.dumps(rows,separators=(",",":")).encode()).hexdigest())
    stream=t.npu.current_stream()
    with ExitStack() as stack:
        def bind(obj,key,fn):
            if key in vars(obj):
                stack.callback(setattr,obj,key,vars(obj)[key])
            else:
                stack.callback(delattr,obj,key)
            setattr(obj,key,fn)
        if kind=="mixed":
            line["calls"]=[]
            def run110(op,kw):
                result=op(**kw)
                line["calls"].append(_measure110(t,op,kw,result[0]))
                return result
            impl=layers[23].self_attn.attn.impl
            bind(impl,"forward_fused_infer_attention",_local109(impl,run110))
        else:
            from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
            probe=_Chain109(t,layers)
            for i in _LAYERS69:
                impl=layers[i].self_attn.attn.impl
                bind(impl,"forward_fused_infer_attention",_local109(impl,probe.see(i)))
                mod=layers[i+1].linear_attn
                bind(mod,"_forward_core",probe.core(i,mod._forward_core))
            tid=get_ident()
            old=AclGraph.fx_run_eagerly
            def run(graph,*args,**kw):
                if (tid==get_ident() and graph.config.get("force_eager") and not kw.get("is_capturing")
                        and not t.npu.is_current_stream_capturing()):
                    return tw_live.private_copy(graph.fx_forward,probe)(*args,**kw)
                return old(graph,*args,**kw)
            bind(AclGraph,"fx_run_eagerly",run)
        result=call()
    _need41(t.npu.current_stream()==stream,"S109 stream")
    stream.synchronize()
    if kind=="chain":
        need={"qkv","o","o_sum","o_norm","up","activation","down","down_sum","down_norm","qkvz","ba"}
        ok=probe.pending is None and all(
            i in probe.fia and all((i,k) in probe.ops for k in need) and
            "next_mixed_qkv" in probe.blocks[i] and probe.blocks[i]["qkv"].shape[-1]==3584
            and not getattr(layers[i+1].linear_attn,"gqa_interleaved_layout",False)
            for i in _LAYERS69)
        flag=t.tensor([int(ok)],device=t.device("npu",rank),dtype=t.int32)
        t.distributed.all_reduce(flag,group=probe.group.device_group)
        line.update(ready=int(flag.item())==4,order=probe.order)
        line["calls"]=[_detail109(t,probe,i,rows,line["ready"]) for i in _LAYERS69]
    path=root/("chain109-r%d.jsonl"%rank)
    with path.open("a" if _done109 else "x") as f:
        print(_json41.dumps(line,separators=(",",":"),allow_nan=False),file=f)
    _done109.add(kind)
    return result
'''


def render(blob):
    if sha256(blob).hexdigest()!=observe97.PARENT or blob.count(observe97.ANCHOR)!=1:
        raise ValueError("S60 drift")
    src=tap69.LIVE
    helper=src[:src.index(b"def _score69")]+src[src.index(b"def _private69"):src.index(b"def _bind69")]
    out=blob.replace(observe97.ANCHOR,b"""            kind=_mode109(ctx,rows)
            if kind:
                answer=_run109(torch,self,where.parent,step+1,rows,kind,lambda:old(self,*a,**kw))
            else:
                answer=old(self,*a,**kw)""")+b"\n"+helper+fia110.LIVE+LIVE
    compile(out,"<S109>","exec")
    return out


def read(root):
    return [sha256((root/("chain109-r%d.jsonl"%r)).read_bytes()).hexdigest() for r in range(4)]
