"""Observe native mixed TP4 reductions. No extra collective in the serving process."""
import ctypes
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import shutil
from threading import get_ident
from types import FunctionType

STEPS = (17, 35)
ROLES = ("o_proj", "down_proj")
WIDTH = 5120
ENV = ("ASCEND_RT_VISIBLE_DEVICES", "HCCL_DETERMINISTIC", "HCCL_OP_EXPANSION_MODE",
       "TASK_QUEUE_ENABLE", "HCCL_ALGO", "HCCL_BUFFSIZE")


def check(ok, label):
    if not ok:
        raise RuntimeError("TokenWeave diagnostic: " + label)


def sha(path):
    h = sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def physical(logical):
    value = ctypes.c_int32(-1)
    rc = ctypes.CDLL("libascendcl.so").aclrtGetPhyDevIdByLogicDevId(logical, ctypes.byref(value))
    check(rc == 0 and value.value >= 0, "cannot read physical device")
    return value.value


def cuts(n):
    return [n//2 - off for off in (0, 64, 128, 192, 256, 512) if off < n//2]


class View:
    def __init__(self, base, **override):
        self.base = base
        self.__dict__.update(override)

    def __getattr__(self, name):
        return getattr(self.base, name)


class Packet(View):
    def __call__(self, *args, **kw):
        return self.observe(self.base, *args, **kw)

    def default(self, *args, **kw):
        return self.observe(self.base.default, *args, **kw)


def private_copy(fn, probe):
    # Scope the observer to this one FX function. Keep all other globals intact.
    torch = fn.__globals__["torch"]
    v = torch.ops.vllm
    v = View(v, unquantized_gemm=Packet(v.unquantized_gemm, observe=probe.gemm),
             all_reduce=Packet(v.all_reduce, observe=probe.reduce))
    env = dict(fn.__globals__, torch=View(torch, ops=View(torch.ops, vllm=v)))
    local = FunctionType(fn.__code__, env, fn.__name__, fn.__defaults__, fn.__closure__)
    local.__kwdefaults__ = fn.__kwdefaults__
    return local


class Capture:
    def __init__(self, weights, rows, torch):
        self.weights = weights
        self.rows, self.torch = rows, torch
        self.last = None
        self.calls = []
        self.errors = []
        self.graphs = set()
        self.reductions = 0

    def gemm(self, op, *args, **kw):
        out = op(*args, **kw)
        try:
            weight = args[1] if len(args) > 1 else kw["weight"]
            role = self.weights.get(weight.data_ptr())
            if role:
                self.last = role, out.data_ptr()
        except Exception as exc:
            self.errors.append("gemm:" + type(exc).__name__)
        return out

    def copy(self, x):
        check(tuple(x.shape) == (self.rows, WIDTH) and x.dtype == self.torch.bfloat16
              and x.is_contiguous(), "tensor geometry")
        return x.detach().view(self.torch.int16).to("cpu", copy=True)

    def reduce(self, op, *args, **kw):
        self.reductions += 1
        pending, self.last = self.last, None
        before = None
        if pending is not None:
            try:
                x = args[0] if args else kw["tensor"]
                group = args[1] if len(args) > 1 else kw["group_name"]
                check(pending[1] == x.data_ptr() and isinstance(group, str)
                      and len(self.calls) < 2, "wrong local projection")
                before = self.copy(x)
            except Exception as exc:
                self.errors.append("before:" + type(exc).__name__)
        result = op(*args, **kw)
        if before is not None:
            try:
                self.calls.append((pending[0], self.reductions, group, before, self.copy(result)))
            except Exception as exc:
                self.errors.append("after:" + type(exc).__name__)
        return result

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
    check(not probe.errors and [c[0] for c in probe.calls] == list(ROLES), "incomplete capture")
    calls = []
    for role, index, group, before, after in probe.calls:
        row = dict(role=role, index=index, group=group)
        for key, tensor in (("x", before), ("y", after)):
            filename = folder / f"{step}-{role}-{key}.bin"
            with os.fdopen(os.open(filename, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600), "wb") as file:
                tensor.numpy().tofile(file)
            row[key] = sha(filename)
        calls.append(row)
    return calls


def register():
    directory = os.getenv("Q38_TW_DIR")
    if not directory:
        return
    root = Path(directory)
    check(root.is_absolute() and root.is_dir() and not root.is_symlink()
          and not root.stat().st_mode & 0o077 and shutil.disk_usage(root).free > (4 << 30),
          "need a fresh private directory and >4 GiB free")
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
                        layer = next(i for i, block in enumerate(layers) if hasattr(block, "self_attn")
                                     and hasattr(block.self_attn, "o_proj"))
                        block = layers[layer]
                        modules = (block.self_attn.o_proj, block.mlp.down_proj)
                        check([tuple(mod.weight.shape) for mod in modules] == [(5120, 1536), (5120, 4352)],
                              "weight layout")
                        weights = {mod.weight.data_ptr(): role for mod, role in zip(modules, ROLES)}
                        folder = root / f"rank-{rank}"
                        folder.mkdir(mode=0o700, exist_ok=number != STEPS[0])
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
                        errors=capture.errors, observed=[c[0] for c in capture.calls])
            try:
                meta["calls"] = save(folder, number, capture)
            finally:
                with (folder / f"{number}.json").open("x") as f:
                    print(json.dumps(meta, allow_nan=False), file=f)
        except Exception as exc:
            print("TW capture incomplete", type(exc).__name__, flush=True)
        return result

    forward._tw_capture = True
    NPUModelRunner._model_forward = forward
