"""One-step extension of the existing trace26 observer; no extra model invocation."""
from contextlib import contextmanager as _context26, ExitStack as _Exit26
from threading import get_ident as _thread26

_base_dispatch26=register
_dispatch26=None


def _take26(serial):
    global _dispatch26
    if serial!=823:
        return None
    outcome,_dispatch26=_dispatch26,None
    return outcome


def _error26(report,phase,exc):
    if len(report["errors"])<8:
        report["errors"].append(phase+"."+type(exc).__name__)


def _mode26(x):
    return None if x is None else str(getattr(x,"name",x)).split(".")[-1]


def _signature26(ctx):
    mode=_mode26(getattr(ctx,"cudagraph_runtime_mode",None))
    d=getattr(ctx,"batch_descriptor",None)
    desc=None if d is None else {k:getattr(d,k,None) for k in ("num_tokens","num_reqs","uniform")}
    return dict(mode=mode,descriptor=desc,capturing=getattr(ctx,"capturing",None))


@_context26
def _replace26(cls,name,fn):
    old=getattr(cls,name)
    setattr(cls,name,fn)
    try:
        yield
    finally:
        setattr(cls,name,old)


class _Projections26:
    """Observe actual forced-eager FX only. Unknown or fused ops remain uncovered."""
    def __init__(self,t,runner,report,group):
        self.t,self.report,self.group=t,report,group
        self.mapping={}
        self.pending=None
        self.values=[]
        layers=getattr(runner.model,"language_model",runner.model).model.layers
        _check21(len(layers)==64,"layer count")
        for i,layer in enumerate(layers):
            o=layer.self_attn.o_proj if hasattr(layer,"self_attn") else layer.linear_attn.out_proj
            for kind,proj,width in (("o",o,1536),("down",layer.mlp.down_proj,4352)):
                _check21(tuple(proj.weight.shape)==(5120,width),"projection weight")
                self.mapping[proj.weight.data_ptr()]=(i,kind,width)
        _check21(len(self.mapping)==128,"weight aliases")

    def copy(self,x,width):
        _check21(x.ndim==2 and x.shape[1]==width and x.shape[0]>=25 and
                 x.dtype==self.t.bfloat16,"projection tensor")
        return x[22].detach().clone()

    def gemm(self,op,*args,**kw):
        point=None
        try:
            weight=args[1] if len(args)>1 else kw["weight"]
            key=self.mapping.get(weight.data_ptr())
            if key is not None:
                _check21(self.pending is None,"unpaired projection")
                x=args[0] if args else kw["input"]
                point=(key,len(x),self.copy(x,key[2]))
        except Exception as exc:
            _error26(self.report,"gemm",exc)
        y=op(*args,**kw)
        if point is not None:
            try:
                self.pending=(y.data_ptr(),point)
            except Exception as exc:
                _error26(self.report,"projection",exc)
        return y

    def reduce(self,op,*args,**kw):
        point,self.pending=self.pending,None
        left=None
        if point is not None:
            try:
                ptr,((layer,kind,width),height,x)=point
                y=args[0] if args else kw["tensor"]
                group=args[1] if len(args)>1 else kw["group_name"]
                _check21(group==self.group and y.data_ptr()==ptr and len(y)==height,"TP identity")
                left=self.copy(y,5120)
            except Exception as exc:
                _error26(self.report,"local",exc)
        z=op(*args,**kw)
        if left is not None:
            try:
                _check21(len(z)==height,"reduction size")
                self.values.append((layer,kind,height,x,left,self.copy(z,5120)))
            except Exception as exc:
                _error26(self.report,"reduce",exc)
        return z

    def finish(self):
        def row(x):
            h=x.cpu().contiguous()
            _check21(bool(self.t.isfinite(h).all()),"nonfinite boundary")
            return _digest22(h,self.t)["sha256"]
        self.report["projections"]=[dict(layer=i,kind=k,height=n,input=row(x),local=row(y),after=row(z))
                                       for i,k,n,x,y,z in self.values]
        _check21(self.pending is None,"unpaired reduction")


def _attach_wrapper26(stack,report,thread,ctx):
    from tw_capture import sha
    from vllm_ascend.compilation import acl_graph
    _check21(sha(acl_graph.__file__)==_ACL26,"ACLGraph source")
    cls=acl_graph.ACLGraphWrapper
    old=cls.__call__
    @wraps(old)
    def call(self,*args,**kw):
        if _thread26()==thread:
            try:
                info=_signature26(ctx)
                info["wrapper_mode"]=_mode26(self.runtime_mode)
                info["matching_entry"]=None
                if info["mode"] not in (None,"NONE") and info["mode"]==info["wrapper_mode"]:
                    entry=self.concrete_aclgraph_entries.get(ctx.batch_descriptor)
                    info["matching_entry"]=getattr(entry,"aclgraph",None) is not None
                report["wrapper"].append(info)
            except Exception as exc:
                _error26(report,"wrapper",exc)
        return old(self,*args,**kw)
    stack.enter_context(_replace26(cls,"__call__",call))


def _attach_fx26(stack,report,thread,t,runner):
    from tw_capture import private_copy
    from vllm.distributed import get_tp_group
    from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
    probe=_Projections26(t,runner,report,get_tp_group().unique_name)
    old=AclGraph.fx_run_eagerly
    @wraps(old)
    def fx(graph,*args,**kw):
        local=None
        if _thread26()==thread:
            try:
                if graph.config.get("force_eager") and not kw.get("is_capturing") and not t.npu.is_current_stream_capturing():
                    names=graph.fx_forward.__code__.co_names
                    if "unquantized_gemm" in names or "all_reduce" in names:
                        local=private_copy(graph.fx_forward,probe)
                        report["fx_functions"]+=1
            except Exception as exc:
                _error26(report,"fx",exc)
        if local is not None:
            return local(*args,**kw)
        return old(graph,*args,**kw)
    stack.enter_context(_replace26(AclGraph,"fx_run_eagerly",fx))
    return probe


def _snap_device26(x,positions,t):
    _check21(x.device.type=="npu" and positions.device.type=="npu" and
             x.dtype in (t.int32,t.int64) and positions.dtype in (t.int32,t.int64) and
             x.ndim==1 and len(x)>=25 and positions.shape[-1]>=25 and
             (positions.ndim==1 or positions.ndim==2 and positions.shape[0]==3),"input ABI")
    return x[:25].detach().clone(),positions[..., :25].detach().clone()


def _device26(x,positions):
    def hashes(items):
        return [digest([int(i)]) for i in items]
    return dict(tokens=hashes(x.cpu().tolist()),
                positions=[hashes(row) for row in positions.cpu().reshape(-1,25).tolist()])


def register():
    _base_dispatch26()
    if not os.getenv("Q38_OBSERVE"):
        return
    import torch
    from tw_capture import sha
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old=NPUModelRunner._model_forward
    if getattr(old,"_dispatch26",False):
        return
    watched=NPUModelRunner._sample
    cells=dict(zip(watched.__code__.co_freevars,watched.__closure__ or ()))
    _check21("serial" in cells and getattr(watched,"_tw_observed",False),"sampler counter")
    @wraps(old)
    def forward(self,*args,**kwargs):
        global _dispatch26
        if cells["serial"].cell_contents!=822:
            return old(self,*args,**kwargs)
        report=dict(errors=[],wrapper=[],fx_functions=0,projections=[],context=None,device=None)
        if _dispatch26 is not None:
            _dispatch26["errors"].append("multiple_forwards")
            return old(self,*args,**kwargs)
        _dispatch26=report
        snapshots=probe=None
        with _Exit26() as stack:
            try:
                from vllm import forward_context
                _check21(sha(forward_context.__file__)==_CONTEXT26,"forward context source")
                ctx=forward_context.get_forward_context()
                report["context"]=_signature26(ctx)
                report["stream_capture"]=bool(torch.npu.is_current_stream_capturing())
                b=self.input_batch
                q=self.query_start_loc.np
                report["width"]=len(b.req_ids)
                report["lengths"]=[int(q[i+1]-q[i]) for i in range(len(b.req_ids))]
                report["padded"]=int(args[0] if args else kwargs["num_tokens_padded"])
                report["uses_mrope"]=bool(getattr(self,"uses_mrope",False))
                x=args[1] if len(args)>1 else kwargs.get("input_ids")
                pos=args[2] if len(args)>2 else kwargs.get("positions")
                report["input_shape"]=None if x is None else list(x.shape)
                report["position_shape"]=None if pos is None else list(pos.shape)
                active=(report["lengths"]==[2]*12+[1] and not report["stream_capture"]
                        and not report["context"]["capturing"])
                if active:
                    thread=_thread26()
                    try:
                        snapshots=_snap_device26(x,pos,torch)
                    except Exception as exc:
                        _error26(report,"device",exc)
                    try:
                        _attach_wrapper26(stack,report,thread,ctx)
                    except Exception as exc:
                        _error26(report,"wrapper_setup",exc)
                    if report["context"]["mode"]=="NONE":
                        try:
                            probe=_attach_fx26(stack,report,thread,torch,self)
                        except Exception as exc:
                            _error26(report,"fx_setup",exc)
            except Exception as exc:
                _error26(report,"context",exc)
            result=old(self,*args,**kwargs)
        try:
            if snapshots is not None:
                report["device"]=_device26(*snapshots)
            if probe is not None:
                probe.finish()
        except Exception as exc:
            _error26(report,"post",exc)
        return result

    forward._dispatch26=True
    NPUModelRunner._model_forward=forward
