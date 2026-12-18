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
import tw_stream as flow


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


class Block:
    def __init__(self,t,group,mapping,n,order,k,stream,verify):
        self.t,self.group,self.mapping,self.n=t,group,mapping,n
        self.order,self.k,self.stream,self.verify=order,k,stream,verify
        self.phase=None
        self.done=[]
        self.flags=[]
        self.token=None
        self.native=None

    def advance(self,op,args,kw):
        # The only legal predecessor is the latest return from this block.
        # Run the intercepted native operator on its actual inputs, never the
        # candidate's own unsplit path. Drop intermediate references promptly.
        first=args[0]
        if self.verify:
            x=self.native if first is self.token else first
            self.native=op(x,*args[1:],**kw)
        self.token=object()
        return self.token

    def compare(self,a,b):
        t=self.t
        check(a.dtype==b.dtype==t.bfloat16 and a.shape==b.shape,"ABI")
        self.flags.append(((a.view(t.int16)==b.view(t.int16)) & t.isfinite(a)).all())

    def gemm(self,op,*args,**kw):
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
            self.compare(self.q,op(self.native,*args[1:],**kw))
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
        if self.phase is None:
            return op(*args,**kw)
        group=args[1] if len(args)>1 else kw["group_name"]
        check(self.phase in ("reduce1","reduce2") and args[0] is self.token and
              group==self.group.unique_name,"collective order")
        self.phase="norm"+self.phase[-1]
        return self.advance(op,args,kw)

    def swiglu(self,op,*args,**kw):
        if self.phase is None:
            return op(*args,**kw)
        check(self.phase=="activation" and args[0] is self.token,"activation order")
        check((args[1] if len(args)>1 else kw.get("dim",-1))==-1,"activation dimension")
        self.phase="down"
        return self.advance(op,args,kw)

    def norm(self,op,*args,**kw):
        if self.phase is None:
            return op(*args,**kw)
        check(self.phase in ("norm1","norm2") and args[0] is self.token,"AddNorm order")
        check((args[3] if len(args)>3 else kw.get("bias")) is None
              and (args[4] if len(args)>4 else kw.get("epsilon",kw.get("eps",1e-6)))==1e-6,
              "AddNorm arguments")
        if self.phase=="norm1":
            self.d.update(res=args[1],w1=args[2])
            self.phase="up"
            self.token,self.res_token=object(),object()
            if self.verify:
                self.native,_,self.res_native=op(self.native,*args[1:],**kw)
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
        if not self.verify and getattr(self,"previous_output",None) is not None:
            # The next Attention/GDN is already queued. Wait on the earlier
            # output only, leaving the current attention free to overlap host
            # dispatch. A per-rank event bounds cross-stream allocator lag.
            self.previous_output.synchronize()
        out=flow.compute(t,self.d,ar,norm,self.order,self.k,self.stream)
        if not self.verify and self.stream is not None:
            self.previous_output=t.npu.Event()
            self.previous_output.record()
        if self.verify:
            self.compare(out["res2"],ref_res)
            self.compare(out["norm2"],self.native)
        self.d=None
        self.q=out["q"]
        self.normalized=out["norm2"].data_ptr()
        self.phase="next"
        return out["norm2"],None,out["res2"]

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
        size=n*5120*2*(3+3+3+2+4+1)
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
            size=min(8064,self.max_num_tokens)*5120*2*11
            scratch=torch.empty(size,dtype=torch.uint8,device=self.device)
            try:
                print("weave-stream-workspace",size,flush=True)
                return original_profile(self,*args,**kwargs)
            finally:
                del scratch
        NPUModelRunner.profile_run=profile_stream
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
                                  core=sha(flow.__file__),pid=os.getpid())),file=io[3])
        group,mapping,stream,fp=io
        k=((n+23)//24)*12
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
            failed=[i for i,v in enumerate(status) if not v]
            print(json.dumps(dict(step=number,n=n,k=k,calls=len(block.done),checks=len(status),
                                  failed=failed)),file=fp)
            # All ranks agree at the model boundary. Never count an inexact step as a pass.
            value=torch.tensor([int(bool(failed))],device="npu",dtype=torch.int32)
            torch.distributed.all_reduce(value,group=group.device_group)
            check(int(value.item())==0,"boundary mismatch")
        elif number==1:
            print(json.dumps(dict(step=number,n=n,k=k,calls=len(block.done))),file=fp)
        return result

    forward._woven=True
    NPUModelRunner._model_forward=forward
