"""Narrow Q38 mixed-frame plugin. Defer a matched chain until its second AddNorm.

FX tensor operations outside the verified block remain native. No markers can
escape the private Python graph. No speculative state or attention is replayed.
"""
from functools import wraps
from pathlib import Path
from types import FunctionType
from threading import get_ident
import os
import json
from importlib.metadata import version

from tw_capture import Packet,View,sha,check,physical
import tw_capture as capture_source
import tw_lean as flow


def private_copy(fn,hook):
    t=fn.__globals__["torch"]
    v=t.ops.vllm
    c=t.ops._C_ascend
    act=t.ops.npu
    ops=View(t.ops,vllm=View(v,unquantized_gemm=Packet(v.unquantized_gemm,observe=hook.gemm),
                              all_reduce=Packet(v.all_reduce,observe=hook.reduce)),
             _C_ascend=View(c,npu_add_rms_norm_bias=Packet(c.npu_add_rms_norm_bias,observe=hook.norm)),
             npu=View(act,npu_swiglu=Packet(act.npu_swiglu,observe=hook.swiglu)))
    local=FunctionType(fn.__code__,dict(fn.__globals__,torch=View(t,ops=ops)),
                       fn.__name__,fn.__defaults__,fn.__closure__)
    local.__kwdefaults__=fn.__kwdefaults__
    return local


def table(layers):
    result={}
    for i,block in enumerate(layers[:-1]):
        nxt=layers[i+1]
        o=block.self_attn.o_proj if hasattr(block,"self_attn") else block.linear_attn.out_proj
        q=nxt.self_attn.qkv_proj if hasattr(nxt,"self_attn") else nxt.linear_attn.in_proj_qkvz
        up=block.mlp.gate_up_proj.weight
        down=block.mlp.down_proj.weight
        check(tuple(o.weight.shape)==(5120,1536) and tuple(up.shape)==(8704,5120)
              and tuple(down.shape)==(5120,4352) and tuple(q.weight.shape) in
              ((4096,5120),(3584,5120)),"not the qualified stack")
        result[o.weight.data_ptr()]=(i,up.data_ptr(),down.data_ptr(),q.weight)
    check(len(result)==63,"layer map")
    return result


class _AltResidual:
    # Only the owning Block knows the tensor. No tensor methods or payload.
    __slots__=()

    def __bool__(self):
        raise RuntimeError("ALT residual used as a value")


def _deny_alt(args,kw):
    for value in args:
        if type(value) is _AltResidual:
            raise RuntimeError("ALT residual bypass")
    for value in kw.values():
        if type(value) is _AltResidual:
            raise RuntimeError("ALT residual keyword bypass")


class Block:
    def __init__(self,t,group,mapping,n,order,k,stream,verify):
        self.t,self.group,self.mapping,self.n=t,group,mapping,n
        self.order,self.k,self.stream,self.verify=order,k,stream,verify
        self.phase=None
        self.done=[]
        self.pending_alt=None
        self.alt_links=0
        self.nd38=[] if verify else None
        self.flags=[]
        self.inputs=[]
        self.token=None
        self.native=None

    def advance(self,op,args,kw):
        # The only legal predecessor is the latest return from this block.
        # Run the intercepted native operator on its actual inputs, never the
        # candidate's own unsplit path. Drop intermediate references promptly.
        first=args[0]
        if self.verify:
            x=self.native if first is self.token else first
            if self.phase in ("reduce1","activation"):
                role="o" if self.phase=="reduce1" else "up"
                self.native=op(x,_nd38(self,args[1],role),*args[2:],**kw)
            else:
                self.native=op(x,*args[1:],**kw)
        self.token=object()
        return self.token

    def compare(self,a,b):
        t=self.t
        check(a.dtype==b.dtype==t.bfloat16 and a.shape==b.shape,"ABI")
        self.flags.append(((a.view(t.int16)==b.view(t.int16)) & t.isfinite(a)).all())

    def gemm(self,op,*args,**kw):
        _deny_alt(args,kw)
        x,w=args[:2]
        ptr=w.data_ptr()
        if self.phase is not None or ptr in self.mapping:
            check(len(args)<=3 and (args[2] if len(args)>2 else kw.get("bias")) is None,"GEMM bias")
        if self.phase is None:
            if ptr not in self.mapping:
                return op(*args,**kw)
            self.layer,self.up,self.down,q=self.mapping[ptr]
            check(self.layer==len(self.done) and len(x)==self.n and x.dtype==self.t.bfloat16,"GEMM order")
            self.d=dict(x=x,wo=w,wq=q)
            self.phase="reduce1"
            return self.advance(op,args,kw)
        if self.phase=="up":
            check(x is self.token and ptr==self.up,"gate")
            self.d["wup"]=w
            self.phase="activation"
            return self.advance(op,args,kw)
        if self.phase=="down":
            check(x is self.token and ptr==self.down,"down")
            self.d["wd"]=w
            self.phase="reduce2"
            return self.advance(op,args,kw)
        check(self.phase=="next" and ptr==self.qptr and x.data_ptr()==self.normalized,"next projection")
        if self.verify:
            self.compare(self.q,op(self.native,_nd38(self,w,"q"),*args[2:],**kw))
            self.native=None
            if hasattr(getattr(self.t,"npu",None),"synchronize"):
                # Verification only. Drain cross-stream temporaries after this
                # layer's arithmetic, not between halves of the overlap.
                self.t.npu.synchronize()
                if getattr(self,"first_step",False) and self.layer in (0,1,7,31,62):
                    print("weave-checked",self.layer,self.t.npu.memory_allocated(),
                          self.t.npu.memory_reserved(),
                          self.t.npu.memory_stats().get("num_alloc_retries",-1),flush=True)
        self.phase=None
        self.done.append(self.layer)
        q,self.q=self.q,None
        return q

    def reduce(self,op,*args,**kw):
        _deny_alt(args,kw)
        if self.phase is None:
            return op(*args,**kw)
        group=args[1] if len(args)>1 else kw["group_name"]
        check(self.phase in ("reduce1","reduce2") and args[0] is self.token and
              group==self.group.unique_name,"collective order")
        self.phase="norm"+self.phase[-1]
        return self.advance(op,args,kw)

    def swiglu(self,op,*args,**kw):
        _deny_alt(args,kw)
        if self.phase is None:
            return op(*args,**kw)
        check(self.phase=="activation" and args[0] is self.token,"activation order")
        check((args[1] if len(args)>1 else kw.get("dim",-1))==-1,"activation dimension")
        self.phase="down"
        return self.advance(op,args,kw)

    def norm(self,op,*args,**kw):
        if self.phase=="norm1":
            _deny_alt(args[:1]+args[2:],kw)
        else:
            _deny_alt(args,kw)
        if self.phase is None:
            return op(*args,**kw)
        check(self.phase in ("norm1","norm2") and args[0] is self.token,"AddNorm order")
        check((args[3] if len(args)>3 else kw.get("bias")) is None
              and (args[4] if len(args)>4 else kw.get("epsilon",kw.get("eps",1e-6)))==1e-6,
              "AddNorm arguments")
        if self.phase=="norm1":
            residual=args[1]
            if self.layer==0:
                check(self.pending_alt is None and self.alt_links==0 and
                      type(residual) is not _AltResidual,"ALT unexpected initial edge")
                native_res=residual
            else:
                edge=self.pending_alt
                check(edge is not None and edge[0]==self.layer and residual is edge[1]
                      and self.alt_links+1==self.layer,"ALT residual consumer")
                residual,native_res=edge[2],edge[3]
                self.pending_alt=None
                self.alt_links+=1
            self.d.update(res=residual,w1=args[2],packed_in=self.layer!=0,packed_out=self.layer!=62)
            self.phase="up"
            self.token,self.res_token=object(),object()
            if self.verify:
                check(native_res is not None,"ALT missing native residual")
                self.input_ref=native_res
                self.native,_,self.res_native=op(self.native,native_res,*args[2:],**kw)
            return self.token,None,self.res_token
        check(args[1] is self.res_token,"residual")
        self.d["w2"]=args[2]
        self.qptr=self.d["wq"].data_ptr()
        t=self.t
        def ar(a):
            return t.ops.vllm.all_reduce(a,self.group.unique_name)
        def norm(y,res,w):
            u,_,v=op(y,res,w,None,1e-6)
            return u,v
        if self.verify:
            self.native,_,ref_res=op(self.native,self.res_native,*args[2:],**kw)
            self.res_native=None
        if not self.verify and self.stream is not None:
            # Block belongs to a single forward. Retire only i-2 on the host.
            # The last two outputs retain their existing device dependencies.
            if self.layer==0:
                self.pending_outputs=[]
            elif len(self.pending_outputs)==2:
                self.pending_outputs[0].synchronize()
                self.pending_outputs.pop(0)
        if self.verify:
            observed = []
            def verifying_norm(y,res,w):
                if w is self.d["w1"]:
                    i = len(observed)
                    check(i<3, "extra residual consumer")
                    if self.layer:
                        check(res is self.d["res"].chunks[i],"ALT input identity")
                    rows = self.order[0].narrow(0,i*self.k,self.k if i<2 else self.n-2*self.k)
                    ref = t.index_select(self.input_ref,0,rows)
                    check(ref.shape==res.shape and ref.dtype==res.dtype==t.bfloat16,"input ABI")
                    observed.append(((res.view(t.int16)==ref.view(t.int16)) & t.isfinite(res)).all())
                return norm(y,res,w)
            out=flow.compute(t,self.d,ar,verifying_norm,self.order,self.k,self.stream)
            self.input_ref = None
            check(len(observed)==3,"missing residual consumer")
            # All three comm producers are joined by the flow. Copy only
            # three boolean scalars to a main-owned tensor, then give back
            # a consumption fence before the allocator can recycle them.
            try:
                self.inputs.append(t.stack(observed))
            finally:
                used = t.npu.Event()
                used.record()
                with t.npu.stream(self.stream):
                    self.stream.wait_event(used)
        else:
            out=flow.compute(t,self.d,ar,norm,self.order,self.k,self.stream)
        if not self.verify and self.stream is not None:
            ready=t.npu.Event()
            ready.record()
            self.pending_outputs.append(ready)
        check(self.pending_alt is None and self.alt_links==self.layer,"ALT edge count")
        if self.verify:
            if self.layer<62:
                self.compare(flow.logical_residual(t,out["res2"],self.stream,self.order,self.k),ref_res)
            else:
                self.compare(out["res2"],ref_res)
            self.compare(out["norm2"],self.native)
        if self.layer<62:
            marker=_AltResidual()
            self.pending_alt=(self.layer+1,marker,out["res2"],ref_res if self.verify else None)
            residual=marker
        else:
            residual=out["res2"]
        self.d=None
        self.q=out["q"]
        self.normalized=out["norm2"].data_ptr()
        self.phase="next"
        return out["norm2"],None,residual

    def run(self,cls,original):
        old=cls.fx_run_eagerly
        tid=get_ident()
        @wraps(old)
        def execute(graph,*args,**kw):
            if (get_ident()==tid and graph.config.get("force_eager") and not kw.get("is_capturing")
                    and not self.t.npu.is_current_stream_capturing()):
                return private_copy(graph.fx_forward,self)(*args,**kw)
            return old(graph,*args,**kw)
        cls.fx_run_eagerly=execute
        try:
            ans=original()
            check(self.phase is None and self.done==list(range(63)),"FX coverage")
            check(self.pending_alt is None and self.alt_links==62 and
                  len(self.flags)==(189 if self.verify else 0),"ALT coverage")
            if self.verify:
                expected=[(i,r) for i in range(63) for r in ("o","up","q")
                          if r!="q" or (i+1)%4!=3]
                check(len(expected)==173 and self.nd38==expected,"independent ND coverage")
            return ans
        finally:
            cls.fx_run_eagerly=old


def with_oracle_workspace(original,torch):
    """Include the duplicate reference and double buffers in the startup probe.

    The default dummy input has no mixed requests so it never measures the
    verifier. Hold an upper bound only during the probe and let vLLM size its
    own KV pool. This wrapper is never installed in the timing arm.
    """
    @wraps(original)
    def profile(self,*args,**kwargs):
        n=min(8064,self.max_num_tokens)
        # 3 reference returns, 3 candidate returns, 3 staging outputs,
        # permutation pair, main/comm producer pairs and finite/bit masks.
        size=n*5120*2*6
        guard=torch.empty(size,dtype=torch.uint8,device=self.device)
        try:
            print("weave-oracle-workspace",size,flush=True)
            return original(self,*args,**kwargs)
        finally:
            del guard
    return profile


def register():
    if not os.getenv("Q38_WEAVE_DIR"):
        return
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    from vllm.distributed import get_tp_group
    import torch
    old=NPUModelRunner._model_forward
    if getattr(old,"_woven",False):
        return
    check(os.getenv("HCCL_DETERMINISTIC")=="true" and all(version(n).split("+")[0]=="0.30.0"
          for n in ("vllm","vllm-ascend")),"environment")
    verify=os.environ["Q38_WEAVE_MODE"]=="verify"
    check(verify or os.environ["Q38_WEAVE_MODE"]=="measure","unknown mode")
    if verify:
        NPUModelRunner.profile_run=with_oracle_workspace(NPUModelRunner.profile_run,torch)
    if not verify:
        # The stock dummy batch never takes our mixed path. Account for
        # three sharded outputs, their ordered copies and two permutations,
        # plus three producer buffers spanning the stream hand-off.
        original_profile=NPUModelRunner.profile_run
        @wraps(original_profile)
        def profile_stream(self,*args,**kwargs):
            size=min(8064,self.max_num_tokens)*5120*2*6
            scratch=torch.empty(size,dtype=torch.uint8,device=self.device)
            try:
                print("weave-stream-workspace",size,flush=True)
                return original_profile(self,*args,**kwargs)
            finally:
                del scratch
        NPUModelRunner.profile_run=profile_stream
    import vtc22 as direct
    check(Path(direct.__file__).resolve()==Path(__file__).resolve().with_name("vtc22.py")
          and sha(direct.__file__)=="6d0f6a53b28918d5c0804369dfc947c5c854e3a8e401683d3b3ce33bb5a0188c","wrong VTC plugin")
    direct.register("verify" if verify else "measure",Path(os.environ["Q38_WEAVE_DIR"])/"vtc22")
    cache={}
    io=None
    number=0

    @wraps(old)
    def forward(self,*args,**kw):
        nonlocal io,number
        def original():
            return old(self,*args,**kw)
        b=self.input_batch
        count=len(b.req_ids)
        if count<2 or torch.npu.is_current_stream_capturing():
            return original()
        q=self.query_start_loc.np
        n=int(q[count])
        if n<7168 or n>8064 or n%2:
            return original()
        pre=sum(int(b.num_computed_tokens_cpu[i])<int(b.num_prompt_tokens[i]) for i in range(count))
        if not 0<pre<count or max(int(q[i+1]-q[i]) for i in range(count))<=256:
            return original()
        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
        if io is None:
            group=get_tp_group()
            rank=group.rank_in_group
            check(group.world_size==4 and torch.npu.current_device()==rank and physical(rank)==rank+2,"map")
            layers=getattr(self.model,"language_model",self.model).model.layers
            out=Path(os.environ["Q38_WEAVE_DIR"])/f"rank-{rank}.jsonl"
            io=(group,table(layers),torch.npu.Stream(),out.open("x",buffering=1))
            print(json.dumps(dict(rank=rank,physical=rank+2,verify=verify,source=sha(__file__),
                                  core=sha(flow.__file__),pid=os.getpid(),
                                  reference=sha(flow.reference.__file__),
                                  capture=sha(capture_source.__file__),
                                  restore=flow.RESTORE,buffers=(6 if verify else 6))),file=io[3])
        group,mapping,stream,fp=io
        k=((n+576)//1152)*384
        if n not in cache:
            cache[n]=flow.indices(torch,f"npu:{group.rank_in_group}",n,k)
        block=Block(torch,group,mapping,n,cache[n],k,stream,verify)
        block.first_step=number==0
        if verify and number==0:
            torch.npu.synchronize()
            torch.npu.empty_cache()
            print("weave-start",n,k,torch.npu.memory_allocated(),torch.npu.memory_reserved(),flush=True)
        result=block.run(AclGraph,original)
        number+=1
        if verify:
            status=torch.stack(block.flags).tolist()
            inputs=torch.cat(block.inputs).tolist()
            check(len(inputs)==189,"input coverage")
            input_failed=[i for i,v in enumerate(inputs) if not v]
            failed=[i for i,v in enumerate(status) if not v]
            print(json.dumps(dict(step=number,n=n,k=k,calls=len(block.done),checks=len(status),
                                  failed=failed,input_checks=len(inputs),input_failed=input_failed)),file=fp)
            # All ranks agree at the model boundary. Never count an inexact step as a pass.
            value=torch.tensor([int(bool(failed or input_failed))],device="npu",dtype=torch.int32)
            torch.distributed.all_reduce(value,group=group.device_group)
            check(int(value.item())==0,"boundary mismatch")
        elif number==1:
            print(json.dumps(dict(step=number,n=n,k=k,calls=len(block.done))),file=fp)
        return result

    forward._woven=True
    NPUModelRunner._model_forward=forward

def _nd38(block, weight, role):
    import torch_npu as npu
    i = block.layer
    check(block.verify and 0 <= i < 63, "reference scope")
    qz = (i + 1) % 4 != 3
    shape = {"o": (5120, 1536), "up": (8704, 5120),
             "q": (4096 if qz else 3584, 5120)}[role]
    selected = role != "q" or qz
    fmt = 29 if selected else 2
    check(tuple(weight.shape) == shape and weight.dtype == block.t.bfloat16
          and int(npu.get_npu_format(weight)) == fmt, "resident role")
    if not selected:
        return weight
    restored = npu.npu_format_cast(weight.detach(), 2)
    check(int(npu.get_npu_format(restored)) == 2 and
          restored.untyped_storage().data_ptr() != weight.untyped_storage().data_ptr()
          and restored.shape == weight.shape and restored.dtype == weight.dtype
          and restored.device == weight.device and restored.is_contiguous()
          and restored.storage_offset() == 0, "ND reference storage")
    block.nd38.append((i, role))
    return restored

_SHA38='f09b086534b5e8106b3f402c9be6f323c75ce5b9b9c2bd3f427a6dd97fea488b'
_PACK38=b'"""Qwen3.8-27B TP4 load-time layout diagnostic. No hooks installed on import.\n\nUse wrap_load_model(native, on_packed) on a fresh worker. The caller persists\nthe JSON receipt via on_packed before control returns to the drafter. Abort\nthe worker on any error, including persistence failure. Never retry partway.\nOnly the four matrices of each of the 63 real projection edges are packed.\n"""\nfrom dis import get_instructions\nfrom functools import wraps\nfrom hashlib import sha256\nfrom importlib.metadata import version\nimport json\nfrom pathlib import Path\nfrom types import FunctionType\n\nND, NZ = 2, 29\nCOUNT = 63\nINDEX = "77042094076611b69791a610065f28b7013b8c621795fa86ddccc8bac7d1b9df"\nSHAPES = {"o": (5120, 1536), "g": (8704, 5120), "d": (5120, 4352),\n          "q": (3584, 5120), "qz": (4096, 5120), "ba": (24, 5120)}\n\n\ndef check(ok, label):\n    if not ok:\n        raise RuntimeError("chain33 NZ: " + label)\n\n\ndef _span(x):\n    store = x.untyped_storage()\n    start = store.data_ptr()\n    size = store.nbytes()\n    check(start > 0 or size == 0, "missing storage")\n    return start, start + size\n\n\ndef _overlap(a, b):\n    return max(a[0], b[0]) < min(a[1], b[1])\n\n\ndef _matrix(x, t, npu, shape, device, fmt):\n    check(x.dtype == t.bfloat16 and tuple(x.shape) == shape and x.device == device\n          and x.is_contiguous() and x.storage_offset() == 0\n          and int(npu.get_npu_format(x)) == fmt, "invalid matrix or format")\n    begin, end = _span(x)\n    check(x.data_ptr() == begin and end-begin == x.numel()*2, "partial storage")\n    return begin, end\n\n\ndef _loose_tensors(owner, t):\n    """Also catch tensor views kept outside the registered module state."""\n    seen = set()\n    def visit(value):\n        if isinstance(value, t.Tensor):\n            yield value\n        elif id(value) not in seen and isinstance(value, (dict, list, tuple)):\n            seen.add(id(value))\n            for item in value.values() if isinstance(value, dict) else value:\n                yield from visit(item)\n    for key, value in vars(owner).items():\n        if key not in ("_parameters", "_buffers", "_modules"):\n            yield from visit(value)\n\n\ndef _inventory(model, t, device, names):\n    # remove_duplicate=False is essential for aliases in sibling/MTP modules.\n    entries = {}\n    spans = {}\n    for kind, members in (("p",model.named_parameters), ("b",model.named_buffers)):\n        for name, value in members(remove_duplicate=False):\n            key = kind, name\n            check(key not in entries, "duplicate registration")\n            span = _span(value) if value.device == device else None\n            if span:\n                spans[key] = span\n            entries[key] = (id(value), span, value.device, value.dtype,\n                            tuple(value.shape), tuple(value.stride()), value.storage_offset())\n    for module in model.modules():\n        for i, value in enumerate(_loose_tensors(module,t)):\n            if value.device == device:\n                spans[("extra",id(module),i)] = _span(value)\n    for name in names:\n        key = "p", name\n        check(key in spans and entries[key][0] == id(model.get_parameter(name)),\n              "unexpected registered weight " + name)\n        check(all(k == key or not _overlap(spans[key], s) for k,s in spans.items()),\n              "aliased weight " + name)\n    return entries, spans\n\n\ndef _scope(prefix):\n    check(prefix in ("", "language_model."), "unknown layer root")\n    active, protected = [], []\n    for i in range(COUNT+1):\n        layer = f"{prefix}model.layers.{i}."\n        full = i % 4 == 3\n        out = "self_attn.o_proj" if full else "linear_attn.out_proj"\n        qkv = "self_attn.qkv_proj" if full else "linear_attn.in_proj_qkvz"\n        q = (i-1, "q" if full else "qz", layer + qkv + ".weight")\n        (active if i else protected).append(q)\n        current = active if i < COUNT else protected\n        for role, suffix in (("o", out), ("g", "mlp.gate_up_proj"), ("d", "mlp.down_proj")):\n            current.append((i, role, layer + suffix + ".weight"))\n        if not full:\n            protected.append((i, "ba", layer+"linear_attn.in_proj_ba.weight"))\n    check(len(active)==252 and len(protected)==52 and\n          len({n for _,_,n in active+protected})==304, "projection scope")\n    selected = [x for x in active if x[1] in ("o","g","qz")]\n    protected += [x for x in active if x[1] in ("q","d")]\n    check(len(selected)==173 and len(protected)==131, "selective scope")\n    return selected, protected\n\n\ndef _targets(model,t,npu,device,shapes,after):\n    prefix = "language_model." if hasattr(model, "language_model") else ""\n    layers = getattr(model, "language_model", model).model.layers\n    check(len(layers)==64 and model.get_submodule(prefix+"model.layers") is layers,\n          "expected 64 layers")\n    active, protected = _scope(prefix)\n    guards = []\n    for j, (_, role, name) in enumerate(active + protected):\n        mod = model.get_submodule(name.rsplit(".",1)[0])\n        p = mod.weight\n        check(mod._parameters.get("weight") is p and model.get_parameter(name) is p\n              and isinstance(p, t.nn.Parameter) and not p.requires_grad and p.grad is None,\n              "parameter identity " + name)\n        if j < len(active):\n            _matrix(p,t,npu,shapes[role],device,NZ if after else ND)\n        else:\n            check(tuple(p.shape)==shapes[role] and p.device==device and p.dtype==t.bfloat16,\n                  "protected weight " + name)\n            guards.append([name,int(npu.get_npu_format(p))])\n    return prefix, active, guards\n\n\ndef _convert(p, t, npu, shape, device, occupied, sample):\n    # Keep one old ND matrix alive only through this layer\'s exact check.\n    from torch.multiprocessing.reductions import StorageWeakRef\n    src = p.detach()\n    source_ref = StorageWeakRef(src.untyped_storage())\n    old = _matrix(src,t,npu,shape,device,ND)\n    packed = npu.npu_format_cast(src,NZ)\n    fresh = _matrix(packed,t,npu,shape,device,NZ)\n    check(all(not _overlap(fresh,s) for s in occupied.values()), "packed storage alias")\n    back = npu.npu_format_cast(packed,ND)\n    restored = _matrix(back,t,npu,shape,device,ND)\n    back_ref = StorageWeakRef(back.untyped_storage())\n    sample()\n    check(not _overlap(restored,fresh) and\n          all(not _overlap(restored,s) for s in occupied.values()), "round-trip alias")\n    check(_matrix(src,t,npu,shape,device,ND) == old and\n          t.equal(src.view(t.int16), back.view(t.int16)), "BF16 round-trip drift")\n    del back\n    # Preserve the vLLM Parameter subclass, loader attributes and object identity.\n    p.data = packed\n    check(_matrix(p,t,npu,shape,device,NZ) == fresh, "format not installed")\n    return fresh, source_ref, back_ref\n\n\ndef _digest(obj):\n    return sha256(json.dumps(obj,sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()\n\n\ndef _summary(prefix,shapes):\n    active,_ = _scope(prefix)\n    sizes = [shapes[role][0]*shapes[role][1]*2 for _,role,_ in active]\n    return dict(schema="q38-layout-33-v1",prefix=prefix,model_layers=64,layers=COUNT,\n                weights=len(active),last_layer=63,source_format=ND,destination_format=NZ,\n                names=[n for _,_,n in active],dtype="bfloat16",shapes={k:list(v) for k,v in shapes.items()},\n                role_counts={role:sum(r==role for _,r,_ in active) for role in ("o","g","d","q","qz")},\n                logical_weight_bytes=sum(sizes),max_two_temporaries_bytes=2*max(sizes))\n\n\ndef _pack(model,t,npu,device,shapes,meter):\n    check(isinstance(model,t.nn.Module), "main module")\n    with t.no_grad():\n        prefix, active, guards = _targets(model,t,npu,device,shapes,False)\n        data = _summary(prefix,shapes)\n        before, spans = _inventory(model,t,device,data["names"])\n        start = meter.memory_allocated()\n        previous = meter.max_memory_allocated()\n        high = start\n        def sample():\n            nonlocal high\n            high = max(high,meter.memory_allocated())\n        changed = set()\n        proof = []\n        for edge,role,name in active:\n            key = "p",name\n            p = model.get_parameter(name)\n            check(id(p)==before[key][0] and _span(p)==spans[key], "input changed "+name)\n            fresh, source, back = _convert(p,t,npu,shapes[role],device,spans,sample)\n            # A weak reference to the *storage*, not just its Python tensor,\n            # also catches unregistered views outside the model. Never hold an\n            # old tensor while packing the next weight. Allow pending copies\n            # to finish before refusing the process.\n            if not (source.expired() and back.expired()):\n                meter.synchronize()\n            check(source.expired() and back.expired(), "retained ND storage "+name)\n            spans[key] = fresh\n            changed.add(key)\n            proof.append([edge,role,name,fresh[1]-fresh[0],True,True,True])\n        check(_targets(model,t,npu,device,shapes,True)==(prefix,active,guards), "post-load paths")\n        after, final = _inventory(model,t,device,data["names"])\n        check(set(before)==set(after) and spans==final and len(changed)==len(active),\n              "module or storage drift")\n        for key, old in before.items():\n            current = after[key]\n            if key in changed:\n                check(old[0]==current[0] and old[1]!=current[1] and old[2:]==current[2:],\n                      "parameter replacement")\n            else:\n                check(old==current, "unrelated parameter or buffer changed")\n        meter.synchronize()\n        end = meter.memory_allocated()\n        peak = meter.max_memory_allocated()\n    data.update(untouched_registered_tensors=len(before)-len(changed),exact_roundtrips=len(proof),\n                source_storages_released=len(proof),restored_storages_released=len(proof),\n                protected_formats=guards,checked_aliases=True,registered_tensors=len(before),\n                proof_columns=["edge","role","name","bytes","exact","source_expired","back_expired"],\n                proof=proof,proof_sha256=_digest(proof),\n                memory=dict(allocated_before=start,allocated_after=end,peak_before=previous,\n                            peak_after=peak,sampled_peak=high,allocated_delta=end-start))\n    return data\n\n\ndef verify_receipt(data):\n    """CPU-safe receipt recheck. The owner separately verifies PID, source, rank\n    mapping, file identity, and four distinct workers. No allocator reset.\n    """\n    prefix = data["prefix"]\n    target = _summary(prefix,SHAPES)\n    check(all(data[k]==v for k,v in target.items()), "scope drift")\n    active,protected = _scope(prefix)\n    check(data["index_sha256"]==INDEX and data["versions"]==["0.30.0","0.30.0"]\n          and data["tp"]==4 and type(data["rank"]) is int and data["rank"] in range(4),\n          "runtime identity")\n    check(data["exact_roundtrips"]==data["source_storages_released"]==\n          data["restored_storages_released"]==len(active) and data["checked_aliases"] is True\n          and data["registered_tensors"]==data["untouched_registered_tensors"]+len(active)\n          and data["untouched_registered_tensors"]>=len(protected), "coverage")\n    check(data["proof_columns"]==["edge","role","name","bytes","exact","source_expired","back_expired"],\n          "proof columns")\n    expected = [[i,k,n,2*SHAPES[k][0]*SHAPES[k][1],True,True,True] for i,k,n in active]\n    check(data["proof_sha256"]==_digest(data["proof"])==_digest(expected), "conversion proof")\n    guarded = data["protected_formats"]\n    check([n for n,_ in guarded]==[n for _,_,n in protected] and\n          all(type(v) is int for _,v in guarded), "protected projections")\n    memory = data["memory"]\n    start,end,prev,peak,high,delta = [memory[k] for k in (\n        "allocated_before","allocated_after","peak_before","peak_after","sampled_peak","allocated_delta")]\n    check(all(type(x) is int for x in (start,end,prev,peak,high,delta)) and\n          0<start<=prev<=peak and start<=high<=peak and 0<end<=peak and delta==end-start,\n          "allocator evidence")\n    return True\n\n\ndef pack(model, *, model_dir=None):\n    """Run after loading a fresh Qwen3.8-27B main module, before graph capture."""\n    import torch\n    import torch_npu\n    from vllm.distributed import get_tp_group\n    versions = [version(k).split("+")[0] for k in ("vllm","vllm-ascend")]\n    check(versions==["0.30.0","0.30.0"], "expected 0.30.0")\n    group = get_tp_group()\n    rank = torch.npu.current_device()\n    check(group.world_size==4 and 0<=rank<4 and group.rank_in_group==rank and\n          not torch.npu.is_current_stream_capturing(), "expected TP4 before graph capture")\n    if model_dir is None:\n        model_dir = getattr(getattr(model,"config",None),"_name_or_path",None)\n    check(model_dir and Path(model_dir).is_dir(), "model directory unavailable")\n    index = Path(model_dir)/"model.safetensors.index.json"\n    pin = sha256(index.read_bytes()).hexdigest()\n    check(pin==INDEX, "unrecognized model index")\n    torch.npu.synchronize()\n    receipt = _pack(model,torch,torch_npu,torch.device("npu",rank),SHAPES,torch.npu)\n    receipt.update(rank=rank,tp=group.world_size,versions=versions,index_sha256=pin)\n    verify_receipt(receipt)\n    return receipt\n\n\ndef wrap_load_model(native,on_packed):\n    """Return a loader, never assign it to the framework or mutate its globals."""\n    check(isinstance(native,FunctionType) and callable(on_packed) and\n          sum(i.opname=="LOAD_GLOBAL" and i.argval=="get_model"\n              for i in get_instructions(native))==1, "unsupported loader")\n    original = native.__globals__["get_model"]\n    check(callable(original), "missing factory")\n\n    @wraps(native)\n    def call(self,*args,**kwargs):\n        calls = 0\n        complete = False\n        def factory(*a,**kw):\n            nonlocal calls,complete\n            calls += 1\n            check(calls==1 and not a and set(kw)=={"vllm_config"} and\n                  kw["vllm_config"] is self.vllm_config, "unexpected model factory call")\n            main = original(**kw)\n            on_packed(pack(main,model_dir=self.vllm_config.model_config.model))\n            complete = True\n            return main\n        check(native.__globals__["get_model"] is original,"factory changed")\n        loader = FunctionType(native.__code__,dict(native.__globals__,get_model=factory),\n                              native.__name__,native.__defaults__,native.__closure__)\n        loader.__kwdefaults__ = native.__kwdefaults__\n        result = loader(self,*args,**kwargs)\n        check(calls==1 and complete, "skipped packing")\n        return result\n    return call\n'

_register38 = register
def register():
    _register38()
    if not os.getenv("Q38_WEAVE_DIR"):
        return
    from types import ModuleType
    from hashlib import sha256
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner.load_model
    if getattr(old, "_resident38", False):
        return
    check(sha256(_PACK38).hexdigest() == _SHA38, "resident loader")
    packer = ModuleType("pack38")
    exec(compile(_PACK38, "<pack38>", "exec"), vars(packer))
    def record(data):
        rank = data["rank"]
        check(physical(rank) == rank + 2, "resident rank")
        out = Path(os.environ["Q38_WEAVE_DIR"]).parent / "q38_resident38"
        out.mkdir(mode=0o700, exist_ok=True)
        check(not out.is_symlink() and not out.stat().st_mode & 0o077, "resident directory")
        data.update(physical=rank+2, source=sha(__file__), pid=os.getpid(),
                    packer=_SHA38, mode=os.environ["Q38_WEAVE_MODE"])
        with (out / f"rank-{rank}.json").open("x", encoding="utf-8") as f:
            print(json.dumps(data, sort_keys=True), file=f)
    wrapped = packer.wrap_load_model(old, record)
    wrapped._resident38 = True
    NPUModelRunner.load_model = wrapped
