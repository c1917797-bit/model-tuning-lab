"""Shape-only check of the actual local output projection. No changes to returned logits."""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import local

RUNNER="7fdd01b9e77c69a93282a7ca8e63bd80f30b3781e85a62369264efd5c312f75e"
LAYER="800bf3a92f54ec3c15f967f94e40bc0f811507c1c23b724bf66beb53b8631d2a"
BASE="6b0603d67b0c756253c2fdc882a3896d2e873a16e9aa2ef877aabca8d36bdb5f"


def register():
    if "q259_head" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm_ascend.worker import model_runner_v1 as runner
    from vllm_ascend.ops import vocab_parallel_embedding as proj
    from vllm.model_executor.layers import logits_processor as base
    from vllm.distributed import get_tensor_model_parallel_rank
    import torch

    for mod, digest in ((runner,RUNNER),(proj,LAYER),(base,BASE)):
        if sha256(Path(mod.__file__).read_bytes()).hexdigest()!=digest:
            raise RuntimeError("unverified head or runner")
    cls = proj.AscendLogitsProcessor
    native = cls._apply_head
    normal = cls._get_logits_normal
    dispatch = runner.NPUModelRunner.execute_model
    if getattr(dispatch,"_head259",False):
        return
    state=local()

    @wraps(dispatch)
    def step(self, scheduler_output, *args, **kwargs):
        sizes = dict(scheduler_output.num_scheduled_tokens)
        if max(sizes.values(),default=0)<=2:
            return dispatch(self,scheduler_output,*args,**kwargs)
        state.pending=(self,sizes)
        try:
            return dispatch(self,scheduler_output,*args,**kwargs)
        finally:
            state.pending=None
            state.event=None
            state.outputs=None

    @wraps(native)
    def project(self,lm_head,hidden_states,embedding_bias):
        y=native(self,lm_head,hidden_states,embedding_bias)
        ctx=getattr(state,"pending",None)
        if ctx is None or hidden_states.ndim!=2 or hidden_states.shape[-1]!=5120:
            return y
        caller,sizes=ctx
        state.pending=None
        m,width=y.shape
        if not (0<m<=64 and y.dtype==hidden_states.dtype==torch.bfloat16 and lm_head.tp_size==4):
            raise RuntimeError("unverified projection geometry")
        rank=get_tensor_model_parallel_rank()
        event=dict(rank=rank,pid=os.getpid(),m=m,width=width,
                   q=[sizes.get(k,0) for k in caller.input_batch.req_ids],tests=[])
        # Verify the same pre-gather rows with no cross-rank or decoder changes.
        state.outputs=[]
        for tile in (1,16,64):
            delta=[]
            pieces=[]
            for first in range(0,m,tile):
                x=hidden_states[first:first+tile]
                count=len(x)
                if count<tile:
                    x=torch.cat([x,x.new_zeros((tile-count,x.shape[1]))],dim=0)
                alternative=native(self,lm_head,x,embedding_bias)[:count]
                pieces.append(alternative)
                observed=y[first:first+count]
                delta.append((alternative!=observed).sum(dim=-1))
            state.outputs.append(torch.cat(pieces).contiguous())
            rows=torch.cat(delta).cpu().tolist()
            event["tests"].append(dict(tile=tile,changed=sum(rows),rows=sum(v!=0 for v in rows)))
        state.event=event
        return y

    @wraps(normal)
    def gather(self,hidden_states,lm_head,embedding_bias):
        y=normal(self,hidden_states,lm_head,embedding_bias)
        ev=getattr(state,"event",None)
        if ev is not None:
            state.event=None
            # Match TP vocabulary layout with the normal, unmodified collective.
            def winning(z):
                return z[..., :self.org_vocab_size].float().argmax(-1).cpu().tolist()
            decisions=[]
            for piece in state.outputs:
                alt=self._gather_logits(piece)
                if ev["rank"]==0 and alt is not None:
                    decisions.append(winning(alt))
                del alt
            state.outputs=None
            if ev["rank"]==0 and y is not None:
                ev["winner"]=[winning(y),*decisions]
                # Individual choices are matched on yyp only. No tensors are retained.
                top=y.float().topk(2,dim=-1).values
                ev["gap"]=(top[:,0]-top[:,1]).cpu().tolist()
            with (Path(os.environ["Q259_TRACE"])/("head-%d.jsonl"%ev["rank"])).open("a") as out:
                print(json.dumps(ev,sort_keys=True,allow_nan=False),file=out)
        return y

    step._head259=True
    runner.NPUModelRunner.execute_model=step
    cls._apply_head=project
    cls._get_logits_normal=gather
