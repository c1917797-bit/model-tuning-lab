"""Time linear projections and TP collectives on nine mixed steps. No stateful call replay."""
from functools import wraps
import json
import os
from pathlib import Path


def register():
    if not os.environ.get("Q38_TIMING"):
        return
    import torch
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner as Runner
    from vllm_ascend.ops import gdn
    from vllm_ascend.ops.linear import AscendUnquantizedLinearMethod as Method
    from vllm.distributed.parallel_state import GroupCoordinator
    GDN = gdn.AscendGatedDeltaNetAttention
    native = Runner._model_forward
    if getattr(native, "_mixed_time", False):
        return
    path = Path(os.environ["Q38_TIMING"])
    series = []
    recording = False
    number = 0

    def event():
        e = torch.npu.Event(enable_timing=True)
        e.record()
        return e

    def observe(obj, name, label):
        func = getattr(obj, name)
        descriptor = vars(obj).get(name)
        @wraps(func)
        def timed(*args, **kw):
            if not recording:
                return func(*args, **kw)
            key = label
            if label == "linear":
                layer = args[1] if len(args) > 1 else kw["layer"]
                key = "linear." + (getattr(layer, "prefix", "") or "").rsplit(".", 1)[-1]
                key += "." + "x".join(str(d) for d in layer.weight.shape)
            a = event()
            result = func(*args, **kw)
            series.append((key, a, event()))
            return result
        setattr(obj, name, staticmethod(timed) if isinstance(descriptor, staticmethod) else timed)

    observe(Method, "apply", "linear")
    observe(GroupCoordinator, "all_reduce", "all_reduce")
    observe(gdn, "causal_conv1d_fn", "conv_prefill")
    observe(gdn, "causal_conv1d_update", "conv_decode")

    @wraps(native)
    def forward(self, *args, **kwargs):
        nonlocal recording, number
        b = self.input_batch
        count = len(b.req_ids)
        if count < 2 or number >= 69:
            return native(self,*args,**kwargs)
        q = self.query_start_loc.np
        lens = [int(q[i+1])-int(q[i]) for i in range(count)]
        starts = [int(n) for n in b.num_computed_tokens_cpu[:count]]
        pre = [i for i,r in enumerate(b.req_ids) if starts[i]<int(b.num_prompt_tokens[i])]
        if not (0 < len(pre) < count and max(lens)>256):
            return native(self,*args,**kwargs)
        number += 1
        if number not in (2,8,17,26,35,44,53,62,69):
            return native(self,*args,**kwargs)
        series.clear()
        recording = True
        first = event()
        try:
            result = native(self,*args,**kwargs)
        finally:
            recording = False
        last = event()
        last.synchronize()
        data = {}
        for label, a, z in series:
            data.setdefault(label,[]).append(a.elapsed_time(z))
        rank = torch.distributed.get_rank()
        with (path / f"timing-{rank}.jsonl").open("a") as out:
            print(json.dumps(dict(rank=rank, number=number, lengths=lens, starts=starts,
                                  pre=pre, forward_ms=first.elapsed_time(last), ms=data,
                                  fused=GDN._fused_chunk_available),
                             allow_nan=False,default=str),file=out)
        return result

    forward._mixed_time = True
    Runner._model_forward = forward
