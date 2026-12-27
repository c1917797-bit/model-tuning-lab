"""Read allocator and device counters around each scheduled forward. Diagnostic only."""
from functools import wraps
import json
import os
from pathlib import Path


def register():
    if "tw_memory238" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    import torch
    old=NPUModelRunner.execute_model
    if getattr(old,"_memory238",False):
        return
    sink=None
    index=0

    def snapshot():
        s=torch.npu.memory_stats()
        free,total=torch.npu.mem_get_info()
        return dict(free=free,total=total,alloc=s["allocated_bytes.all.current"],
                    peak=s["allocated_bytes.all.peak"],reserved=s["reserved_bytes.all.current"],
                    reserved_peak=s["reserved_bytes.all.peak"],retries=s["num_alloc_retries"],oom=s["num_ooms"])

    @wraps(old)
    def forward(self,scheduler_output,*args,**kwargs):
        nonlocal sink,index
        if sink is None:
            folder=Path(os.environ["Q38_WEAVE_DIR"]).parent
            sink=(folder/f"mem238-{os.getpid()}.jsonl").open("x",buffering=1)
        n=scheduler_output.total_num_scheduled_tokens
        left=snapshot()
        result=old(self,scheduler_output,*args,**kwargs)
        right=snapshot()
        print(json.dumps(dict(index=index,n=n,before=left,after=right)),file=sink)
        index+=1
        return result

    forward._memory238=True
    NPUModelRunner.execute_model=forward
