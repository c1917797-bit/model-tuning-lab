"""Diagnostic only. Digest complete new prompts at local GEMM and TP boundaries."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import get_ident
from types import FunctionType

RUNNER="7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e"


class View:
    def __init__(self, base, **override):
        self.base = base
        self.__dict__.update(override)

    def __getattr__(self, name):
        return getattr(self.base, name)


class Packet(View):
    def __call__(self, *args, **kw):
        return self.observe(self.base, *args, **kw)

    def default(self, *args, **kw):
        return self.observe(self.base.default, *args, **kw)


def stamp(ids):
    return sha256(json.dumps(list(ids),separators=(",",":")).encode()).hexdigest()


def register():
    if "q262_probe" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm_ascend.worker import model_runner_v1 as runner
    from vllm.distributed import get_tensor_model_parallel_rank
    import torch

    if sha256(Path(runner.__file__).read_bytes()).hexdigest()!=RUNNER:
        raise RuntimeError("unverified runner")
    cls=runner.NPUModelRunner
    original=cls.execute_model
    if getattr(original,"_proj262",False):
        return

    @wraps(original)
    def step(self,scheduler_output,*args,**kw):
        counts=list(scheduler_output.num_scheduled_tokens.values())
        if not counts or max(counts)<=2 or torch.npu.is_current_stream_capturing():
            return original(self,scheduler_output,*args,**kw)
        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
        rank=get_tensor_model_parallel_rank()
        layers=getattr(self.model,"language_model",self.model).model.layers
        weights={}
        for i in range(4):
            block=layers[i]
            mats={"gate":block.mlp.gate_up_proj,"down":block.mlp.down_proj}
            if hasattr(block,"linear_attn"):
                lin=block.linear_attn
                mats.update(qkvz=lin.in_proj_qkvz,ba=lin.in_proj_ba,out=lin.out_proj)
            else:
                mats.update(qkv=block.self_attn.qkv_proj,out=block.self_attn.o_proj)
            for name,m in mats.items():
                weights[m.weight.data_ptr()]=f"{i}.{name}"
        fresh={r.req_id:stamp(r.prompt_token_ids) for r in scheduler_output.scheduled_new_reqs}
        tid=get_ident()
        eager=AclGraph.fx_run_eagerly
        log={}
        n=sum(counts)
        spans=[]
        pending={}

        def boundaries():
            ids=list(self.input_batch.req_ids)
            starts=[int(v) for v in self.query_start_loc.np[:len(ids)+1]]
            if not (starts[0]==0 and starts[-1]==n and len(ids)==len(counts) and
                    all(b-a==scheduler_output.num_scheduled_tokens[r]
                        for r,a,b in zip(ids,starts,starts[1:]))):
                raise ValueError("request to row binding")
            for r,a,b in zip(ids,starts,starts[1:]):
                if r in fresh:
                    spans.append((fresh[r],a,b))
            if len(spans)!=len(fresh):
                raise ValueError("missing prompt")

        def digest(key,x):
            if not spans:
                boundaries()
            if key in log or x.ndim!=2 or len(x)<n or x.dtype!=torch.bfloat16:
                raise ValueError("unexpected projection "+key)
            cpu=x[:n].detach().contiguous().view(torch.uint8).cpu().numpy()
            raw=memoryview(cpu).cast("B")
            stride=cpu.shape[1]
            log[key]=dict(width=int(x.shape[1]),height=len(x),
                hashes=[[sha256(raw[a*stride:b*stride]).hexdigest(),
                         sha256(raw[(b-1)*stride:b*stride]).hexdigest()] for _,a,b in spans])

        def inspect(op,*a,**k):
            y=op(*a,**k)
            if get_ident()!=tid or len(a)<2:
                return y
            key=weights.get(a[1].data_ptr())
            if key is not None and key+".in" not in log:
                digest(key+".in",a[0])
                digest(key+".local",y)
                if key.endswith((".out",".down")):
                    pending[y.data_ptr()]=key
            return y

        def reduce(op,*a,**k):
            key=pending.pop(a[0].data_ptr(),None) if a and get_ident()==tid else None
            y=op(*a,**k)
            if key is not None:
                digest(key+".tp",y)
            return y

        def watch(graph,*a,**k):
            if (get_ident()==tid and graph.config.get("force_eager") and not k.get("is_capturing")
                    and not torch.npu.is_current_stream_capturing() and fresh):
                fn=graph.fx_forward
                t=fn.__globals__["torch"]
                v=View(t.ops.vllm,unquantized_gemm=Packet(t.ops.vllm.unquantized_gemm,observe=inspect),
                       all_reduce=Packet(t.ops.vllm.all_reduce,observe=reduce))
                proxy=View(t,ops=View(t.ops,vllm=v))
                clone=FunctionType(fn.__code__,dict(fn.__globals__,torch=proxy),fn.__name__,fn.__defaults__,fn.__closure__)
                clone.__kwdefaults__=fn.__kwdefaults__
                return clone(*a,**k)
            return eager(graph,*a,**k)
        AclGraph.fx_run_eagerly=watch
        try:
            result=original(self,scheduler_output,*args,**kw)
        finally:
            AclGraph.fx_run_eagerly=eager
        rec=dict(rank=rank,pid=os.getpid(),counts=counts,spans=spans,observed=log)
        with (Path(os.environ["Q191_CONTROL"])/("observer-%d.jsonl"%rank)).open("a") as out:
            print(json.dumps(rec),file=out)
        return result

    step._proj262=True
    cls.execute_model=step
