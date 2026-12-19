"""Q32 TokenWeave+ALT attribution. Derived from mixed_time.py. No tensor exports."""
from hashlib import sha256
from functools import wraps
import json
import os
from pathlib import Path


def register():
    if not os.environ.get("Q38_TIMING"):
        return
    import torch
    import tw_live
    if os.getenv("Q38_WEAVE_MODE")!="measure":
        raise RuntimeError("measure-only observation")
    tw_live.register()
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner as Runner
    from vllm_ascend.ops import gdn
    from vllm_ascend.attention.attention_v1 import AscendAttentionBackendImpl as Attention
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
            a = event()
            result = func(*args, **kw)
            series.append((label, a, event()))
            return result
        setattr(obj, name, staticmethod(timed) if isinstance(descriptor, staticmethod) else timed)

    # Measure whole ALT intervals at every block. Rotate detailed timers over
    # one layer in eight. Each pair of events belongs to a single stream.
    project = tw_live.flow.compute
    ordinal = 0
    detailed = []
    @wraps(project)
    def observe_project(t,d,ar,norm,order,k,stream):
        nonlocal ordinal
        if not recording:
            return project(t,d,ar,norm,order,k,stream)
        layer = ordinal
        ordinal += 1
        if (d.get("packed_in"),d.get("packed_out"))!=(layer>0,layer<62):
            raise RuntimeError("residual edge")
        marks = {} if layer%8==number%8 else None
        a = event()
        out = project(t,d,ar,norm,order,k,stream,profile=marks)
        z = event()
        series.append(("projection",a,z))
        if marks is not None:
            detailed.append(layer)
            for name in ("o","mlp","q","ar1","ar2"):
                for i in ("0","1"):
                    key=name+"."+i
                    series.append((key,marks[key+".start"],marks[key+".end"]))
            for label,lo,hi in (
                    ("gather0",a,marks["o.0.start"]),
                    ("handoff_and_gather1",marks["o.0.end"],marks["o.1.start"]),
                    ("gap_before_mlp0",marks["o.1.end"],marks["mlp.0.start"]),
                    ("gap_before_mlp1",marks["mlp.0.end"],marks["mlp.1.start"]),
                    ("gap_before_q0",marks["mlp.1.end"],marks["q.0.start"]),
                    ("gap_before_q1",marks["q.0.end"],marks["q.1.start"]),
                    ("restore",marks["q.1.end"],z)):
                series.append((label,lo,hi))
        return out
    tw_live.flow.compute = observe_project

    original_device = gdn.DeviceOperator
    class DeviceView:
        def __getattr__(self, attr):
            return getattr(original_device, attr)
        def fla_gdn_prefill(self,*args,**kw):
            if not recording:
                return original_device.fla_gdn_prefill(*args,**kw)
            a=event()
            raw=kw["fused_fwd"]
            def kernel(*x,**y):
                m=event()
                result=raw(*x,**y)
                series.append(("fla_kernel",m,event()))
                return result
            out=original_device.fla_gdn_prefill(*args,**dict(kw,fused_fwd=kernel))
            series.append(("fla_call",a,event()))
            return out
    gdn.DeviceOperator=DeviceView()
    observe(GDN, "_forward_core", "gdn_core")
    observe(GDN, "_chunk_gated_delta_rule_fused", "fused_chunk")
    observe(gdn, "chunk_gated_delta_rule", "fallback_chunk")
    observe(Attention, "forward", "attention")
    observe(Attention, "forward_fused_infer_attention", "fia_path")
    observe(Attention, "_forward_fia_chunked_prefill_split", "split_fia")

    @wraps(native)
    def forward(self, *args, **kwargs):
        nonlocal recording, number, ordinal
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
        ordinal = 0
        detailed.clear()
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
                                  pre=pre, layers=detailed, calls=ordinal,
                                  source=sha256(Path(__file__).read_bytes()).hexdigest(),
                                  worker=os.getpid(), forward_ms=first.elapsed_time(last), ms=data,
                                  fused=GDN._fused_chunk_available),
                             allow_nan=False,default=str),file=out)
        return result

    forward._mixed_time = True
    Runner._model_forward = forward
