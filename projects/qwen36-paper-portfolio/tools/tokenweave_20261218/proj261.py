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
    if "q261_proj" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm_ascend.worker import model_runner_v1 as runner
    from vllm.distributed import get_tensor_model_parallel_rank
    from q38_weave import tw_live as live
    import torch

    if sha256(Path(runner.__file__).read_bytes()).hexdigest()!=RUNNER:
        raise RuntimeError("unverified runner")
    cls=runner.NPUModelRunner
    original=cls.execute_model
    if getattr(original,"_proj261",False):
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
            reqs=len(self.input_batch.req_ids)
            starts=[int(v) for v in self.query_start_loc.np[:reqs+1]]
            if not (starts[0]==0 and starts[-1]==n and
                    sorted(b-a for a,b in zip(starts,starts[1:]))==sorted(counts)):
                raise RuntimeError("live query boundaries")
            row["starts"]=starts
            # Every real prefix of a mixed step, never a preselected question or a past schedule.
            if min(counts)<=2 and len(x)==n:
                pieces=[]
                for idx in range(1,len(starts)-1):
                    last=starts[idx]
                    if last-starts[idx-1]<=2:
                        continue
                    alt=op(x[:last],*a[1:],**k)
                    if alt.shape!=y[:last].shape:
                        raise ValueError("prefix projection")
                    pieces.append((idx,(alt!=y[:last]).sum(-1)))
                    del alt
                for idx,delta in pieces:
                    changed=delta.cpu().tolist()
                    row["trials"].append(dict(queries=idx,rows=starts[idx],
                        changed=[sum(changed[lo:hi]) for lo,hi in zip(starts[:idx],starts[1:idx+1])]))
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
        with (Path(os.environ["Q261_TRACE"])/("proj-%d.jsonl"%rank)).open("a") as out:
            print(json.dumps(rec,sort_keys=True),file=out)
        return result

    step._proj261=True
    cls.execute_model=step
