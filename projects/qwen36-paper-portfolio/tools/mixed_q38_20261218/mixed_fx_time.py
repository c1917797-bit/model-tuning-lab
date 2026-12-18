"""Observe actual dispatched TP collectives and GEMMs on nine mixed steps."""
from functools import wraps
import json
import os
from pathlib import Path


def register():
    if not os.environ.get("Q38_TIMING"):
        return
    import torch
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner as Runner
    from collections import Counter
    from torch.utils._python_dispatch import TorchDispatchMode
    native = Runner._model_forward
    if getattr(native, "_mixed_time", False):
        return
    path = Path(os.environ["Q38_TIMING"])
    number = 0

    def event():
        e = torch.npu.Event(enable_timing=True)
        e.record()
        return e

    class Measure(TorchDispatchMode):
        def __init__(self):
            super().__init__()
            self.series = []
            self.counts = Counter()
            self.other = Counter()

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            kw = kwargs or {}
            name = func._schema.name
            if name == "vllm::unquantized_gemm":
                label = "linear." + "x".join(str(d) for d in args[1].shape)
            elif name == "vllm::all_reduce":
                label = "all_reduce"
            else:
                self.other[name] += 1
                return func(*args, **kw)
            # Sample one call in eight by shape. Rotate the offset across
            # mixed batches and include the first call for rare shapes.
            i = self.counts[label]
            self.counts[label] += 1
            if i and i % 8 != number % 8:
                return func(*args, **kw)
            first = event()
            result = func(*args, **kw)
            self.series.append((label, first, event()))
            return result

    @wraps(native)
    def forward(self, *args, **kwargs):
        nonlocal number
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
        probe = Measure()
        first = event()
        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
        from threading import get_ident
        worker = get_ident()
        original = AclGraph.fx_run_eagerly

        @wraps(original)
        def timed(graph, *inputs, **options):
            if (get_ident() != worker or not graph.config.get("force_eager")
                    or torch.npu.is_current_stream_capturing()):
                return original(graph,*inputs,**options)
            with probe:
                return original(graph,*inputs,**options)
        AclGraph.fx_run_eagerly = timed
        try:
            result = native(self,*args,**kwargs)
        finally:
            AclGraph.fx_run_eagerly = original
        last = event()
        last.synchronize()
        data = {}
        for label, a, z in probe.series:
            data.setdefault(label,[]).append(a.elapsed_time(z))
        rank = torch.distributed.get_rank()
        with (path / f"timing-{rank}.jsonl").open("a") as out:
            print(json.dumps(dict(rank=rank, number=number, lengths=lens, starts=starts, pre=pre,
                                  forward_ms=first.elapsed_time(last), ms=data, counts=probe.counts,
                                  other=probe.other.most_common(15)), allow_nan=False),file=out)
        return result

    forward._mixed_time = True
    Runner._model_forward = forward
