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

from .tw_capture import Packet,View,sha,check,physical
from . import tw_capture as capture_source
from . import tw_lean as flow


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
    def __init__(self,t,group,mapping,n,order,k,stream,verify,extended):
        self.extended=extended
        self.t,self.group,self.mapping,self.n=t,group,mapping,n
        self.order,self.k,self.stream,self.verify=order,k,stream,verify
        self.phase=None
        self.done=[]
        self.pending_alt=None
        self.alt_links=0
        self.nd38=[] if verify and extended else None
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
            if self.extended and self.phase in ("reduce1","activation"):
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
            reference_args=(_nd38(self,w,"q"),*args[2:]) if self.extended else args[1:]
            self.compare(self.q,op(self.native,*reference_args,**kw))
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
            if self.verify and self.extended:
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


def _install_long_workspace(runner, torch):
    """Check mixed-path capacity after real KV allocation and graph capture.

    The native dry run and the mixed forward do not execute simultaneously.
    Keep the native sizing pass intact. Reserve twice the six-buffer envelope
    as a separate allocation test before serving. Never force a KV block count.
    """
    from vllm_ascend.worker.worker import NPUWorker
    warmup = NPUWorker.compile_or_warm_up_model
    execute = runner.execute_model
    if getattr(warmup, "_weave_workspace", False):
        return

    @wraps(warmup)
    def admit(worker, *args, **kwargs):
        cfg = worker.cache_config
        model = worker.model_runner
        if (worker.model_config.max_model_len != 66048 or model.max_num_tokens != 8064
                or cfg.num_gpu_blocks_override is not None or cfg.kv_cache_memory_bytes is not None
                or cfg.gpu_memory_utilization != 0.94):
            raise RuntimeError("q38_weave 64K requires 0.94 utilization and automatic KV sizing")
        result = warmup(worker, *args, **kwargs)
        size = 2 * 8064 * 5120 * 2 * 6
        torch.npu.synchronize()
        torch.npu.empty_cache()
        before, total = torch.npu.mem_get_info()
        if before < size + (8 << 20):
            raise RuntimeError("insufficient free device memory after warmup")
        scratch = torch.empty(size, device=model.device, dtype=torch.uint8)
        try:
            if scratch.numel() != size:
                raise RuntimeError("workspace size")
            during = torch.npu.mem_get_info()[0]
        finally:
            del scratch
            torch.npu.empty_cache()
        released = torch.npu.mem_get_info()[0]
        print("weave-post-guard", json.dumps(dict(pid=os.getpid(), total=total,
              before=before, during=during, released=released, probe=size)), flush=True)
        return result

    @wraps(execute)
    def forward(self, scheduler_output, *args, **kwargs):
        # Only release unused cached memory at the first large mixed shape
        # and the first large odd shape (native projection fallback).
        phase = getattr(self, "_weave_memory_phase", 0)
        if phase < 2:
            n = scheduler_output.total_num_scheduled_tokens
            counts = scheduler_output.num_scheduled_tokens
            if phase == 0 and n >= 7168 and counts and min(counts.values()) <= 2:
                torch.npu.empty_cache()
                self._weave_memory_phase = phase = 1
            if phase == 1 and 7168 <= n <= 8064 and n % 2:
                torch.npu.empty_cache()
                self._weave_memory_phase = 2
        return execute(self, scheduler_output, *args, **kwargs)

    admit._weave_workspace = True
    NPUWorker.compile_or_warm_up_model = admit
    runner.execute_model = forward


def _install_stream(extended):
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
    elif extended:
        _install_long_workspace(NPUModelRunner, torch)
    else:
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
    from . import vtc22 as direct
    check(Path(direct.__file__).resolve()==Path(__file__).resolve().with_name("vtc22.py")
          and sha(direct.__file__)=="d2ce2a3909234910a2c70d37caed13e121877308b1c5d0a9df6c74ab0ded1185","wrong VTC plugin")
    direct.register("verify" if verify else "measure",Path(os.environ["Q38_WEAVE_DIR"])/"vtc22", guarded=extended)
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
                                  restore=flow.RESTORE,buffers=(12 if extended and not verify else 6))),file=io[3])
        group,mapping,stream,fp=io
        k=((n+576)//1152)*384
        if n not in cache:
            cache[n]=flow.indices(torch,f"npu:{group.rank_in_group}",n,k)
        block=Block(torch,group,mapping,n,cache[n],k,stream,verify,extended)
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

def install(extended):
    _install_stream(extended)
    if not extended:
        return
    from . import pack38 as packer
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    old = NPUModelRunner.load_model
    if getattr(old, "_resident38", False):
        return
    check(sha(packer.__file__) == _SHA38, "resident loader")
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
