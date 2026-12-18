"""Native BF16 projection chain capture. All tensors stay private on the target."""
from tw_capture import (check,sha,physical,ENV,Packet,View)
import os
import shutil
import json
from hashlib import sha256
from pathlib import Path
from functools import wraps
from importlib.metadata import version
from threading import get_ident
from types import FunctionType

STEPS={17:3,35:2,48:19,55:14}


def private_copy(fn,probe):
    t=fn.__globals__["torch"]
    v=t.ops.vllm
    c=t.ops._C_ascend
    ops=View(t.ops,vllm=View(v,unquantized_gemm=Packet(v.unquantized_gemm,observe=probe.gemm),
                              all_reduce=Packet(v.all_reduce,observe=probe.reduce)),
             _C_ascend=View(c,npu_add_rms_norm_bias=Packet(c.npu_add_rms_norm_bias,observe=probe.norm)))
    local=FunctionType(fn.__code__,dict(fn.__globals__,torch=View(t,ops=ops)),
                       fn.__name__,fn.__defaults__,fn.__closure__)
    local.__kwdefaults__=fn.__kwdefaults__
    return local


class HostCopies(dict):
    """Snapshot activations immediately, avoiding any change to live model storage."""
    def __init__(self):
        super().__init__()
        self.ptr={}
        self.fmt={}

    def __setitem__(self,key,value):
        import torch_npu
        self.ptr[key]=value.data_ptr()
        self.fmt[key]=int(torch_npu.get_npu_format(value))
        cpu=value.detach().to("cpu",copy=True).contiguous()
        super().__setitem__(key,cpu)


class Capture:
    def __init__(self, weights, rows, torch):
        self.weights=weights
        self.torch=torch
        self.data=HostCopies()
        self.errors=[]
        self.graphs=set()
        self.reductions=0
        self.pending=None
        self.norm_index=None

    def gemm(self,op,*args,**kw):
        out=op(*args,**kw)
        x,w=args[:2]
        role=self.weights.get(w.data_ptr())
        if role:
            self.data["w"+role]=w
            if role=="o":
                self.data["x"]=x
            if role=="d":
                self.data["act"]=x
            self.data["down" if role=="d" else role]=out
            if role in ("o","d"):
                self.pending=(out.data_ptr(),"1" if role=="o" else "2")
        return out

    def reduce(self,op,*args,**kw):
        self.reductions+=1
        out=op(*args,**kw)
        if self.pending:
            ptr,i=self.pending
            self.pending=None
            if args[0].data_ptr()!=ptr:
                self.errors.append("wrong reduction input")
            self.norm_index=i
            self.data["ar"+i]=out
        return out

    def norm(self,op,*args,**kw):
        out=op(*args,**kw)
        if self.norm_index:
            i=self.norm_index
            self.norm_index=None
            if args[0].data_ptr()!=self.data.ptr["ar"+i]:
                self.errors.append("wrong norm input")
            if i=="1":
                self.data["res"]=args[1]
            self.data["w"+i]=args[2]
            self.data["norm"+i]=out[0]
            self.data["res"+i]=out[2]
        return out

    def run(self, graph_type, forward):
        owner = get_ident()
        native = graph_type.fx_run_eagerly

        @wraps(native)
        def run(graph, *args, **kw):
            if get_ident() != owner:
                return native(graph, *args, **kw)
            try:
                fn = graph.fx_forward
                names = fn.__code__.co_names
                eligible = (("unquantized_gemm" in names or "all_reduce" in names)
                            and graph.config.get("force_eager") and not kw.get("is_capturing")
                            and not self.torch.npu.is_current_stream_capturing())
                if eligible:
                    self.graphs.add(sha256(fn.__code__.co_code).hexdigest())
                    fn = private_copy(fn, self)
            except Exception as exc:
                self.errors.append("graph:" + type(exc).__name__)
                eligible = False
            # Never retry a forward, including when a native operation raises.
            return fn(*args, **kw) if eligible else native(graph, *args, **kw)

        graph_type.fx_run_eagerly = run
        try:
            return forward()
        finally:
            graph_type.fx_run_eagerly = native



def save(folder, step, probe):
    import torch_npu
    result={}
    for key,v in probe.data.items():
        check(v.dtype==probe.torch.bfloat16,"type")
        f=folder/f"{step}-{key}.bin"
        fmt=probe.data.fmt[key]
        cpu=v.view(probe.torch.int16)
        with os.fdopen(os.open(f,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o600),"wb") as stream:
            cpu.numpy().tofile(stream)
        result[key]=dict(shape=list(v.shape),fmt=fmt,sha256=sha(f))
    return result


def register():
    directory = os.getenv("Q38_TW_DIR")
    if not directory:
        return
    root = Path(directory)
    check(root.is_absolute() and root.is_dir() and not root.is_symlink()
          and not root.stat().st_mode & 0o077 and shutil.disk_usage(root).free > (32 << 30),
          "need a fresh private directory and >32 GiB free")
    check(os.getenv("HCCL_DETERMINISTIC") == "true"
          and all(version(n).split("+")[0] == "0.30.0" for n in ("vllm", "vllm-ascend")),
          "expected deterministic 0.30")
    import torch
    from vllm_ascend.worker.model_runner_v1 import NPUModelRunner
    from vllm.distributed import get_tp_group
    native = NPUModelRunner._model_forward
    if getattr(native, "_tw_capture", False):
        return
    number = 0

    @wraps(native)
    def forward(self, *a, **k):
        nonlocal number

        def original():
            return native(self, *a, **k)

        capture = None
        try:
            b = self.input_batch
            count = len(b.req_ids)
            if number < max(STEPS) and count >= 2:
                q = self.query_start_loc.np
                lens = [int(q[i+1]) - int(q[i]) for i in range(count)]
                starts = [int(x) for x in b.num_computed_tokens_cpu[:count]]
                pre = [i for i in range(count) if starts[i] < int(b.num_prompt_tokens[i])]
                if 0 < len(pre) < count and max(lens) > 256:
                    number += 1
                    if number in STEPS and not torch.npu.is_current_stream_capturing():
                        from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
                        group = get_tp_group()
                        rank = group.rank_in_group
                        logical = torch.npu.current_device()
                        check(group.world_size == 4 and 0 <= rank < 4 and logical == rank, "rank")
                        layers = getattr(self.model, "language_model", self.model).model.layers
                        check(len(layers) == 64 and 0 < sum(lens) <= 8064, "model geometry")
                        layer=STEPS[number]
                        block=layers[layer]
                        nxt=layers[layer+1]
                        o=block.self_attn.o_proj if hasattr(block,"self_attn") else block.linear_attn.out_proj
                        q=nxt.self_attn.qkv_proj if hasattr(nxt,"self_attn") else nxt.linear_attn.in_proj_qkvz
                        weights={m.weight.data_ptr():k for k,m in (("o",o),("up",block.mlp.gate_up_proj),
                                ("d",block.mlp.down_proj),("q",q))}
                        folder = root / f"rank-{rank}"
                        folder.mkdir(mode=0o700, exist_ok=number != min(STEPS))
                        meta = dict(step=number, rank=rank, pid=os.getpid(), logical=logical,
                                    physical=physical(logical), layer=layer, q=lens, pre=pre,
                                    starts=starts, tp=group.unique_name, source=sha(__file__),
                                    env={key: os.getenv(key) for key in ENV})
                        capture = Capture(weights, sum(lens), torch)
        except Exception as exc:
            print("TW capture setup skipped", type(exc).__name__, flush=True)
        if capture is None:
            return original()
        result = capture.run(AclGraph, original)
        try:
            meta.update(graphs=sorted(capture.graphs), reductions=capture.reductions,
                        errors=capture.errors)
            try:
                meta["tensors"] = save(folder, number, capture)
            finally:
                with (folder / f"{number}.json").open("x") as f:
                    print(json.dumps(meta, allow_nan=False), file=f)
        except Exception as exc:
            print("TW capture incomplete", type(exc).__name__, flush=True)
        return result

    forward._tw_capture = True
    NPUModelRunner._model_forward = forward
