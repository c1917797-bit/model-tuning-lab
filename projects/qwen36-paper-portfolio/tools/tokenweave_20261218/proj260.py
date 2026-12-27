"""On-device first GDN projection witness. Preserve the actual output and row order."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import get_ident
from types import FunctionType

RUNNER="7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e"


def register():
    if "q260_proj" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm_ascend.worker import model_runner_v1 as runner
    from vllm.distributed import get_tensor_model_parallel_rank
    from q38_weave import tw_live as live
    import torch

    if sha256(Path(runner.__file__).read_bytes()).hexdigest()!=RUNNER:
        raise RuntimeError("unverified runner")
    cls=runner.NPUModelRunner
    original=cls.execute_model
    if getattr(original,"_proj260",False):
        return

    @wraps(original)
    def step(self,scheduler_output,*args,**kw):
        counts=list(scheduler_output.num_scheduled_tokens.values())
        if not counts or max(counts)<=2 or torch.npu.is_current_stream_capturing():
            return original(self,scheduler_output,*args,**kw)
        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
        rank=get_tensor_model_parallel_rank()
        first=getattr(self.model,"language_model",self.model).model.layers[0].linear_attn
        weights={first.in_proj_qkvz.weight.data_ptr():"qkvz",first.in_proj_ba.weight.data_ptr():"ba"}
        tid=get_ident()
        eager=AclGraph.fx_run_eagerly
        gemm=live.Block.gemm
        log={}
        n=sum(counts)

        def observe(op,a,k):
            y=op(*a,**k)
            if get_ident()!=tid or len(a)<2:
                return y
            x,w=a[:2]
            key=weights.get(w.data_ptr())
            if key is None or key in log:
                return y
            if not (x.ndim==2 and len(x)>=n and x.shape[1]==5120 and
                    y.ndim==2 and len(y)==len(x) and y.dtype==torch.bfloat16):
                raise ValueError("first projection")
            row=dict(visible=n,rows=len(x),width=y.shape[1],trials=[])
            for size in (256,1024):
                mismatch=[]
                for lo in range(0,n,size):
                    part=x[lo:min(lo+size,n)]
                    valid=len(part)
                    if valid<size:
                        part=torch.cat((part,part.new_zeros((size-valid,part.shape[1]))))
                    alt=op(part,*a[1:],**k)
                    mismatch.append((alt[:valid]!=y[lo:lo+valid]).sum(-1))
                changed=torch.cat(mismatch).cpu().tolist()
                row["trials"].append(dict(tile=size,changed=sum(changed),
                    rows=sum(z!=0 for z in changed),first=next((i for i,z in enumerate(changed) if z),None)))
            log[key]=row
            return y

        def woven(block,op,*a,**k):
            if get_ident()==tid and len(a)>=2 and a[1].data_ptr() in weights:
                return observe(lambda *args,**kw: gemm(block,op,*args,**kw),a,k)
            return gemm(block,op,*a,**k)

        def inspect(op,*a,**k):
            return observe(op,a,k)

        def watch(graph,*a,**k):
            if (get_ident()==tid and graph.config.get("force_eager") and not k.get("is_capturing")
                    and not torch.npu.is_current_stream_capturing() and len(log)<2):
                fn=graph.fx_forward
                t=fn.__globals__["torch"]
                v=live.View(t.ops.vllm,unquantized_gemm=live.Packet(t.ops.vllm.unquantized_gemm,observe=inspect))
                proxy=live.View(t,ops=live.View(t.ops,vllm=v))
                clone=FunctionType(fn.__code__,dict(fn.__globals__,torch=proxy),fn.__name__,fn.__defaults__,fn.__closure__)
                clone.__kwdefaults__=fn.__kwdefaults__
                return clone(*a,**k)
            return eager(graph,*a,**k)
        AclGraph.fx_run_eagerly=watch
        live.Block.gemm=woven
        try:
            result=original(self,scheduler_output,*args,**kw)
        finally:
            live.Block.gemm=gemm
            AclGraph.fx_run_eagerly=eager
        rec=dict(rank=rank,pid=os.getpid(),counts=counts,observed=log)
        with (Path(os.environ["Q260_TRACE"])/("proj-%d.jsonl"%rank)).open("a") as out:
            print(json.dumps(rec,sort_keys=True),file=out)
        return result

    step._proj260=True
    cls.execute_model=step
