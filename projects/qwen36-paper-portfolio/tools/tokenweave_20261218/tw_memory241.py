"""Observe post-graph admission with per-forward counters. Diagnostic only."""
from functools import wraps
import json
import os
from pathlib import Path


def register():
    if "tw_memory241" not in os.getenv("VLLM_PLUGINS","").split(","):
        return
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    import torch
    old=NPUModelRunner.execute_model
    if getattr(old,"_memory241",False):
        return
    from vllm_ascend.worker.worker import NPUWorker
    from q38_weave import tw_live
    from guard241 import install_admission
    install_admission(NPUWorker,NPUModelRunner,tw_live,torch)
    sink=None
    index=0

    trimmed=False
    fallback_seen=False
    replays=0
    replay=torch.npu.NPUGraph.replay

    @wraps(replay)
    def observed(graph,*args,**kwargs):
        nonlocal replays
        value=replay(graph,*args,**kwargs)
        replays+=1
        return value

    torch.npu.NPUGraph.replay=observed

    def snapshot():
        s=torch.npu.memory_stats()
        free,total=torch.npu.mem_get_info()
        return dict(free=free,total=total,alloc=s["allocated_bytes.all.current"],
                    peak=s["allocated_bytes.all.peak"],reserved=s["reserved_bytes.all.current"],
                    reserved_peak=s["reserved_bytes.all.peak"],retries=s["num_alloc_retries"],oom=s["num_ooms"])

    @wraps(old)
    def forward(self,scheduler_output,*args,**kwargs):
        nonlocal sink,index,trimmed,fallback_seen
        if sink is None:
            folder=Path(os.environ["Q38_WEAVE_DIR"]).parent
            sink=(folder/f"mem241-{os.getpid()}.jsonl").open("x",buffering=1)
        n=scheduler_output.total_num_scheduled_tokens
        trim=None
        counts=scheduler_output.num_scheduled_tokens
        if not trimmed and n>=7168 and counts and min(counts.values())<=2:
            trim=snapshot()
            torch.npu.empty_cache()
            trimmed=True
        transition=None
        if trimmed and not fallback_seen and 7168<=n<=8064 and n%2:
            # First large unaligned batch returns to native projections.
            # Do not let the allocator discover this via a failed allocation.
            transition=snapshot()
            torch.npu.empty_cache()
            fallback_seen=True
        torch.npu.reset_peak_memory_stats()
        start=replays
        left=snapshot()
        result=old(self,scheduler_output,*args,**kwargs)
        right=snapshot()
        print(json.dumps(dict(index=index,n=n,before=left,after=right,trim=trim,transition=transition,replays=replays-start)),file=sink)
        index+=1
        return result

    forward._memory241=True
    NPUModelRunner.execute_model=forward
