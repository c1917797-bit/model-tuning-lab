"""Native profiling windows selected by real MTP1 geometry. For diagnosis only."""
import os
import json
from pathlib import Path
from types import SimpleNamespace


def register():
    if not os.environ.get("TRACE_DIR"):
        return
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    from vllm_ascend.profiler.torch_npu_profiler import TorchNPUProfilerWrapper
    base=NPUModelRunner.execute_model
    if getattr(base,"_two_windows",False):
        return
    dest=Path(os.environ["TRACE_DIR"])
    dest.mkdir(exist_ok=True)
    state=dict(active=None,seen=set(),counts={},left=0)

    def call(self, scheduler_output, *args, **kwargs):
        import torch
        if not torch.distributed.is_initialized():
            return base(self,scheduler_output,*args,**kwargs)
        rank=torch.distributed.get_rank()
        nums=scheduler_output.num_scheduled_tokens
        total=sum(nums.values())
        n=len(nums)
        spec=scheduler_output.scheduled_spec_decode_tokens
        d=len(spec)
        phase=("mixed" if 10<=d<=25 and total>6400 else
               "decode" if n==32 and total==64 and d==32 else "other")
        state["counts"][phase]=state["counts"].get(phase,0)+1
        def emit(event):
            row=dict(rank=rank, pid=os.getpid(), event=event, phase=phase, window=state["active"],
                     batch=n, rows=total, spec=d, counts=state["counts"])
            with (dest/f"window-{rank}.jsonl").open("a") as f:
                f.write(json.dumps(row)+"\n")
        if state["active"] and not state["left"]:
            torch.npu.synchronize()
            state.pop("prof").stop()
            emit("closed")
            state["active"]=None
        if (phase!="other" and phase not in state["seen"] and not state["active"]
                and state["counts"][phase] >= (5 if phase=="decode" else 3)):
            cfg=SimpleNamespace(profiler="torch",torch_profiler_dir=str(dest/phase),
                                torch_profiler_with_stack=False,torch_profiler_with_memory=False)
            prof=TorchNPUProfilerWrapper._create_profiler(cfg,f"bound-rank{rank}")
            state.update(prof=prof,active=phase,left=3 if phase=="decode" else 2)
            state["seen"].add(phase)
            torch.npu.synchronize()
            prof.start()
        if state["active"]:
            state["left"]-=1
            emit("record")
        return base(self,scheduler_output,*args,**kwargs)
    call._two_windows=True
    NPUModelRunner.execute_model=call
