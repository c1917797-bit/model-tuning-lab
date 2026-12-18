"""Q32 qualification on npugraph_ex FX. Install alongside the pinned original.

The original plugin still owns request admission, capture guards, publication
scope and four-rank evidence. Only the interception point moves to the three
operator calls emitted by the compiler. This runs the full native path too.
"""
from functools import wraps
from hashlib import sha256
import json
import os
from pathlib import Path
from threading import get_ident
from types import FunctionType

import q38_apc_mtp as base

BASE_SHA = "3039d82d19c429a9bba9ac88a322625a623be87c547a76861e7419c6d16fee20"
NORM, QKVZ, BA = base.MODULES
SHAPES = {NORM: (5120,), QKVZ: (4096, 5120), BA: (24, 5120)}


class _View:
    """Override a few Python lookups in a private function namespace."""
    def __init__(self, original, **fields):
        self._original = original
        self.__dict__.update(fields)

    def __getattr__(self, key):
        return getattr(self._original, key)


class _Packet(_View):
    def __init__(self, original, apply):
        super().__init__(original)
        self.apply = apply

    def default(self, *args, **kwargs):
        return self.apply(self._original.default, *args, **kwargs)

    def __call__(self, *args, **kwargs):
        return self.apply(self._original, *args, **kwargs)


def _fx_copy(func, norm, gemm):
    """Reuse the actual FX bytecode. No edits to torch.ops or an installed wheel."""
    orig = func.__globals__["torch"]
    c, v = orig.ops._C_ascend, orig.ops.vllm
    ops = _View(orig.ops,
                _C_ascend=_View(c, npu_gemma_rms_norm=_Packet(c.npu_gemma_rms_norm, norm)),
                vllm=_View(v, unquantized_gemm=_Packet(v.unquantized_gemm, gemm)))
    env = dict(func.__globals__, torch=_View(orig, ops=ops))
    clone = FunctionType(func.__code__, env, func.__name__, func.__defaults__, func.__closure__)
    clone.__kwdefaults__ = func.__kwdefaults__
    return clone


def _qualify(modules, cache, starts, count, forward, graph_type, evidence):
    import torch

    require = base.require
    require(starts and set(modules) == set(SHAPES) and (not cache or set(cache) == set(SHAPES)),
            "incomplete FX input")
    require(all(tuple(modules[k].weight.shape) == shape for k, shape in SHAPES.items()),
            "unexpected layer-zero weights")
    owner = get_ident()
    pending, checks = {}, {}
    observations = evidence["calls"] = []
    graphs = evidence["graphs"] = []
    evidence["checks"] = checks
    building = not cache
    original = graph_type.fx_run_eagerly

    def apply(is_norm, op, x, weight, *extra, **kw):
        output = op(x, weight, *extra, **kw)
        if len(checks) == 3:
            return output
        candidates = (NORM,) if is_norm else (QKVZ, BA)
        name = next((k for k in candidates if weight.shape == modules[k].weight.shape
                     and weight.device == modules[k].weight.device
                     and weight.data_ptr() == modules[k].weight.data_ptr()), None)
        if len(observations) < 12:
            observations.append(dict(op="npu_gemma_rms_norm" if is_norm else "unquantized_gemm",
                                     dispatch=type(op).__name__, input=list(x.shape),
                                     weight=list(weight.shape), bound=name))
        if name is None:
            return output
        require(name not in checks and x.ndim == 2 and x.shape == (count, SHAPES[NORM][0])
                and x.dtype == weight.dtype == torch.bfloat16 and x.device == weight.device
                and weight.stride() == modules[name].weight.stride(), "FX input ABI")
        if is_norm:
            require(type(output) in (tuple, list) and len(output) == 2, "Gemma RMSNorm ABI")
        else:
            require(all(arg is None for arg in extra) and all(v is None for v in kw.values()),
                    "biased local projection")
        ref = output[0] if is_norm else output
        require(ref.shape == (count, SHAPES[name][0]) and ref.dtype == x.dtype
                and ref.device == x.device, "FX output ABI")
        if building:
            start = starts[0]
            before = x[start:start+base.WIDTH].detach().clone()
            saved = ref[start:start+base.WIDTH].detach().clone()
            require(len(before) == len(saved) == base.WIDTH and bool(before.isfinite().all())
                    and bool(saved.isfinite().all()), "bad FX publication")
            pending[name] = (before, saved)
            checks[name] = "build"
            return output
        before, saved = cache[name]
        if not all(base.equal(x[i:i+base.WIDTH], before) for i in starts):
            checks[name] = "input_mismatch"
            return output

        def project(t):
            out = op(t, weight, *extra, **kw)
            return out[0] if is_norm else out

        result = base.compact(x, starts, saved, project)
        if result.stride() != ref.stride() or not base.equal(result, ref):
            checks[name] = "frame_mismatch"
            return output
        checks[name] = "served_exact"
        # Preserve native rstd for the entire frame, including every draft row.
        return type(output)((result, output[1])) if is_norm else result

    @wraps(original)
    def run(graph, *args, **kwargs):
        if get_ident() != owner or len(checks) == 3:
            return original(graph, *args, **kwargs)
        fn = graph.fx_forward
        code = getattr(fn, "__code__", None)
        names = set(getattr(code, "co_names", ()))
        if len(graphs) < 4:
            graphs.append(dict(kind=type(fn).__name__, force_eager=bool(graph.config.get("force_eager")),
                               names=sorted(n for n in names if any(t in n for t in
                                            ("gemm", "norm", "linear", "mm", "gdn")))[:24],
                               code=sha256(code.co_code).hexdigest() if code else None))
        if not {"npu_gemma_rms_norm", "unquantized_gemm"} <= names:
            return original(graph, *args, **kwargs)
        require(graph.config.get("force_eager") and not kwargs.get("is_capturing")
                and not torch.npu.is_current_stream_capturing(), "unsafe FX graph")
        # AclGraph.fx_run_eagerly delegates directly to fx_forward in this ABI.
        local = _fx_copy(fn, lambda *a, **k: apply(True, *a, **k), lambda *a, **k: apply(False, *a, **k))
        return local(*args, **kwargs)

    graph_type.fx_run_eagerly = run
    try:
        result = forward()
    finally:
        graph_type.fx_run_eagerly = original
    require(set(checks) == set(SHAPES), "missing FX layer-zero calls, inspect fx-rank evidence")
    if building:
        cache.update(pending)
    return result, checks


def qualify(modules, cache, starts, count, forward):
    from npugraph_ex._acl_concrete_graph.acl_graph import AclGraph
    from vllm.distributed import get_tp_group
    rank = get_tp_group().rank_in_group
    folder = Path(os.environ["Q38_APC_MTP_DIR"])
    row = dict(rank=rank, pid=os.getpid(), source=sha256(Path(__file__).read_bytes()).hexdigest(),
               base=BASE_SHA, starts=starts, width=count, phase="trial" if cache else "build")
    try:
        result = _qualify(modules, cache, starts, count, forward, AclGraph, row)
        row["complete"] = True
        return result
    except BaseException as exc:
        row.update(complete=False, error=type(exc).__name__)
        raise
    finally:
        with (folder/f"fx-rank-{rank}.jsonl").open("x" if row["phase"] == "build" else "a") as out:
            print(json.dumps(row, allow_nan=False), file=out)


def register():
    if not os.environ.get("Q38_APC_MTP_DIR"):
        return
    base.require(sha256(Path(base.__file__).read_bytes()).hexdigest() == BASE_SHA, "wrong base probe")
    base.qualify = qualify
    base.register()
