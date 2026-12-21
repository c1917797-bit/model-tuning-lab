"""Appended to dispatch26. Only layer 19, rows 22 and 23 of the one selected forward."""


def _flat26(x):
    return [int(i) for i in x.detach().cpu().reshape(-1).tolist()]


def _pages26(t,tensor,blocks,page,end):
    # Bound temporary copies to at most eight complete pages. The final page
    # is sliced before transfer. Neither unused pages nor padding are hashed.
    import numpy as np
    whole,tail=divmod(end,page)
    _check21(tensor.dtype==t.bfloat16 and tensor.ndim==4 and
             tuple(tensor.shape[1:]) in ((page,1,256),(1,page,256)) and
             min(blocks)>=0 and max(blocks)<len(tensor) and
             len(blocks)==whole+int(bool(tail)),"KV pages")
    view=tensor.detach().view(len(tensor),page,256)
    sums={k:sha256() for k in ("prompt","decode","target","draft")}
    ranges=(("prompt",0,32768),("decode",32768,33245),("target",33245,33246),("draft",33246,33247))
    grid=[]
    def consume(begin,buffer):
        values=buffer.cpu().contiguous().view(t.int16).numpy().reshape(-1,256)
        _check21(not np.any((values.view(np.uint16)&0x7f80)==0x7f80),"nonfinite KV")
        for k,lo,hi in ranges:
            i,j=max(begin,lo),min(begin+len(values),hi)
            if i<j:
                sums[k].update(values[i-begin:j-begin].tobytes())
        for i in range(0,len(values),64):
            grid.append(sha256(values[i:i+64].tobytes()).hexdigest())
    for i in range(0,whole,8):
        ids=t.tensor(blocks[i:min(whole,i+8)],device=view.device,dtype=t.int64)
        consume(i*page,view.index_select(0,ids))
    if tail:
        consume(whole*page,view[blocks[-1],:tail])
    return dict(grid=grid,**{k:h.hexdigest() for k,h in sums.items()})


def _cache26(t,cache,meta):
    key,value=cache
    _check21(key.ndim==4 and key.shape==value.shape,"KV shape")
    page=int(key.shape[1]*key.shape[2])
    _check21(page in (64,128,256,512),"KV page size")
    end=33247
    pages=(end+page-1)//page
    starts=_flat26(meta.query_start_loc)
    lengths=_flat26(meta.seq_lens)
    slots=_flat26(meta.slot_mapping)
    _check21(starts[11:13]==[22,24] and lengths[11]==end,"logical geometry")
    blocks=_flat26(meta.block_tables[11,:pages])
    _check21(len(set(blocks))==pages and slots[22:24]==[
        blocks[i//page]*page+i%page for i in (33245,33246)],"physical writes")
    return dict(length=end,page=page,pages=pages,block_digest=digest(blocks),
                k=_pages26(t,key,blocks,page,end),v=_pages26(t,value,blocks,page,end))


class _Focus26(_Projections26):
    def __init__(self,t,runner,report,group):
        self.t,self.report,self.group=t,report,group
        layers=getattr(runner.model,"language_model",runner.model).model.layers
        self.layer=layers[19].self_attn
        self.attn=self.layer.attn
        self.name=self.attn.layer_name
        qkv=self.layer.qkv_proj.weight
        o=self.layer.o_proj.weight
        _check21(len(layers)==64 and self.name=="language_model.model.layers.19.self_attn.attn" and
                 tuple(qkv.shape)==(3584,5120) and tuple(o.shape)==(5120,1536),"layer identity")
        self.qkv=qkv.data_ptr()
        self.mapping={o.data_ptr():(19,"o",1536)}
        self.pending=None
        self.values=[]
        self.rows={}
        self.active=False
        self.calls=0
        self.cache=None
        self.focus=report["focus"]=dict(layer=19,name=self.name,row=22,metadata=None,stages={})

    def put(self,k,x,width):
        try:
            _check21(k not in self.rows and x.dtype==self.t.bfloat16 and len(x)==25
                     and x.numel()==25*width,"focus ABI")
            self.rows[k]=x[22:24].detach().clone().reshape(2,width)
        except Exception as exc:
            _error26(self.report,k,exc)

    def gemm(self,op,*args,**kw):
        w=args[1] if len(args)>1 else kw["weight"]
        ptr=w.data_ptr()
        if ptr==self.qkv:
            self.active=True
            self.put("norm",args[0] if args else kw["input"],5120)
            out=op(*args,**kw)
            self.put("qkv",out,3584)
            return out
        if ptr in self.mapping:
            self.put("o_in",args[0] if args else kw["input"],1536)
            self.active=False
        return super().gemm(op,*args,**kw)

    def sigmoid(self,op,*args,**kw):
        captured=False
        if self.active:
            try:
                x=args[0] if args else kw.get("input",kw.get("self"))
                if x.numel()==25*1536:
                    self.put("sigmoid_in",x,1536)
                    captured=True
            except Exception as exc:
                _error26(self.report,"sigmoid",exc)
        y=op(*args,**kw)
        if captured:
            self.put("sigmoid_out",y,1536)
        return y

    def attention(self,op,impl,layer,query,key,value,kv_cache,attn_metadata,*args,**kw):
        self.calls+=1
        self.put("query",query,1536)
        self.put("key",key,256)
        self.put("value",value,256)
        output=op(impl,layer,query,key,value,kv_cache,attn_metadata,*args,**kw)
        self.put("attn_out",output,1536)
        self.cache=(kv_cache,attn_metadata)
        return output

    def finish(self):
        super().finish()
        self.focus["calls"]=self.calls
        output=self.focus["stages"]
        def snapshots(x):
            z=x.cpu().contiguous()
            _check21(bool(self.t.isfinite(z).all()),"nonfinite boundary")
            return [dict(sha=_digest22(row,self.t)["sha256"],width=row.numel(),
                         heads=[_digest22(h,self.t)["sha256"] for h in row.reshape(-1,256)]
                         if row.numel()==1536 else []) for row in z]
        for k,x in self.rows.items():
            output[k]=snapshots(x)
        if "qkv" in self.rows:
            qkv=self.rows["qkv"].cpu()
            qg=qkv[:,:3072].reshape(2,6,2,256)
            for k,x in (("packed_query",qg[:,:,0]),("packed_gate",qg[:,:,1]),
                        ("packed_key",qkv[:,3072:3328]),("packed_value",qkv[:,3328:])):
                output[k]=snapshots(x.reshape(2,-1))
        if all(k in self.rows for k in ("unified_out","sigmoid_out","o_in")):
            # Compare the real O input to the product using exactly representable BF16 operands.
            x,y,z=(self.rows[k].cpu() for k in ("unified_out","sigmoid_out","o_in"))
            merged=(x.float()*y.float()).bfloat16().view(self.t.int16)
            self.focus["product_equal"]=[bool((a==b).all()) for a,b in zip(merged,z.view(self.t.int16))]
        if self.cache is not None:
            self.focus["metadata"]=_cache26(self.t,*self.cache)

    def split(self,op,*args,**kw):
        result=op(*args,**kw)
        if self.active:
            try:
                q,k,v,g=result
                self.put("split_q",q,1536)
                self.put("split_k",k,256)
                self.put("split_v",v,256)
                self.put("gate",g,1536)
            except Exception as exc:
                _error26(self.report,"split",exc)
        return result

    def unified(self,op,*args,**kw):
        name=args[4] if len(args)>4 else kw.get("layer_name")
        keep=self.active and name==self.name
        if keep:
            for i,(k,width) in enumerate((("query",1536),("key",256),("value",256))):
                self.put("arg_"+k,args[i] if len(args)>i else kw.get(k),width)
        result=op(*args,**kw)
        if keep:
            self.put("unified_out",args[3] if len(args)>3 else kw.get("output"),1536)
        return result


def _focus_copy26(fn,probe):
    from tw_capture import private_copy,View,Packet
    local=private_copy(fn,probe)
    t=local.__globals__["torch"]
    v=t.ops.vllm
    v=View(v,triton_split_qkv_rmsnorm_mrope=Packet(v.triton_split_qkv_rmsnorm_mrope,observe=probe.split),
           unified_attention_with_output=Packet(v.unified_attention_with_output,observe=probe.unified))
    def gate(*a,**kw):
        return probe.sigmoid(t.sigmoid,*a,**kw)
    local.__globals__["torch"]=View(t,ops=View(t.ops,vllm=v),sigmoid=gate)
    return local


def _attach_fx26(stack,report,thread,t,runner):
    from tw_capture import sha
    from vllm.distributed import get_tp_group
    from vllm_ascend.attention import attention_v1
    from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
    _check21(sha(attention_v1.__file__)==_ATTENTION26,"attention implementation")
    probe=_Focus26(t,runner,report,get_tp_group().unique_name)
    cls=attention_v1.AscendAttentionBackendImpl
    native=cls.forward
    @wraps(native)
    def attention(impl,*a,**kw):
        layer=a[0] if a else kw.get("layer")
        if (_thread26()==thread and layer is probe.attn and impl is probe.attn.impl and
            getattr(layer,"layer_name",None)==probe.name and not t.npu.is_current_stream_capturing()):
            return probe.attention(native,impl,*a,**kw)
        return native(impl,*a,**kw)
    stack.enter_context(_replace26(cls,"forward",attention))
    old=AclGraph.fx_run_eagerly
    @wraps(old)
    def fx(graph,*args,**kw):
        local=None
        if _thread26()==thread:
            try:
                if graph.config.get("force_eager") and not kw.get("is_capturing") and not t.npu.is_current_stream_capturing():
                    names=graph.fx_forward.__code__.co_names
                    if any(k in names for k in ("unquantized_gemm","all_reduce","sigmoid",
                                                 "triton_split_qkv_rmsnorm_mrope","unified_attention_with_output")):
                        local=_focus_copy26(graph.fx_forward,probe)
                        report["fx_functions"]+=1
            except Exception as exc:
                _error26(report,"fx",exc)
        if local is not None:
            return local(*args,**kw)
        return old(graph,*args,**kw)
    stack.enter_context(_replace26(AclGraph,"fx_run_eagerly",fx))
    return probe
