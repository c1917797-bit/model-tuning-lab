"""Opt-in head-first GDN prefill for the pinned 0.30 A2/A3 stack.

Only the layout around the existing last-axis norm changes. Native GDN
still owns convolution, state gathering, recurrent decode and scattering.
"""
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import inspect
import json
import os
from pathlib import Path


PINS = {
    "gdn": "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "device_op": "f4392f346816c85f138d7e033a924c6b628ae684cd4fcd7a6d8818518351b5c9",
    "norm": (
        "520f4513ef4fc97e6b88dc07877cca8e29da0d34e44673fe989e3af002d86381",
        "07657e33f2240cf39e8dec9991d00022181b43946a8c1497c6c236bf4c230126",
    ),
}


def need(ok, message):
    if not ok:
        raise RuntimeError("GDN prefill probe: " + message)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def bypass_reason(t, q, k, v, g, beta, state, meta):
    if meta.keep_meta is not None:
        return "empty_segments"
    if q.device.type != "npu" or state.dtype != t.float32:
        return "backend_or_state"
    if (q.ndim != 4 or q.shape != k.shape or q.shape[0] != 1
            or q.shape[1] < 2 or q.shape[-1] != 128 or v.ndim != 4
            or v.shape[:2] != q.shape[:2] or v.shape[-1] != q.shape[-1]
            or g.shape != v.shape[:-1] or beta.shape != g.shape
            or state.ndim != 4 or state.shape[1:] != (v.shape[2], 128, 128)):
        return "geometry"
    for x in (q, k, v):
        # A parent [head,token,width] can have an aligned token stride.
        # An actually token-major tensor gets no benefit from this path.
        if (x.dtype != t.bfloat16 or x.stride(-1) != 1
                or x.stride(1) != x.shape[-1] or x.stride(2) < x.shape[1] * x.shape[-1]):
            return "layout"
    return None


def head_first(t, norm, q, k, v, g, beta, initial_state, scale, prebuilt_meta, fused_fwd):
    """The norm reduces over D only, so permuting complete rows commutes."""
    qh = norm(q.transpose(1, 2).contiguous()).contiguous()
    kh = norm(k.transpose(1, 2).contiguous()).contiguous()
    vh = v.transpose(1, 2).contiguous()
    packed = initial_state.contiguous().transpose(-1, -2).contiguous()
    out, final, *_ = fused_fwd(
        qh, kh, vh, g.to(t.float32).contiguous(), beta.to(v.dtype).contiguous(),
        initial_state=packed, output_final_state=True, chunk_size=64,
        cu_seqlens=prebuilt_meta.cu_seqlens_host,
        chunk_indices=prebuilt_meta.chunk_indices_chunk64_host,
        scale=scale, layout="BNSD", use_exp2=False, use_qk_l2norm_in_kernel=False,
        allow_neg_eigval=False, disable_recompute=True, state_v_first=False,
    )
    return out, final.transpose(-1, -2).contiguous()


def exact(t, native, trial):
    """Compare every bit, including the sign of zero. Reject non-finite values."""
    checks = []
    for a, b in zip(native, trial, strict=True):
        need(a.shape == b.shape and a.dtype == b.dtype and a.device == b.device, "result ABI")
        need(a.dtype in (t.bfloat16, t.float32), "unexpected result dtype")
        as_int = t.int16 if a.dtype == t.bfloat16 else t.int32
        checks.extend(((a.contiguous().view(as_int) == b.contiguous().view(as_int)).all(),
                       t.isfinite(a).all()))
    need(len(checks) == 4, "expected output and final state")
    return [bool(x) for x in t.stack(checks).tolist()]


def paired(t, native, trial, reverse):
    """Time the same adapter boundary in both orders on the current stream."""
    events = [t.npu.Event(enable_timing=True) for _ in range(3)]
    functions = [native, trial]
    if reverse:
        functions.reverse()
    events[0].record()
    first = functions[0]()
    events[1].record()
    second = functions[1]()
    events[2].record()
    a, b = (second, first) if reverse else (first, second)
    checks = exact(t, a, b)
    events[-1].synchronize()
    ms = [e.elapsed_time(f) for e, f in zip(events, events[1:])]
    if reverse:
        ms.reverse()
    return b, dict(native_ms=ms[0], candidate_ms=ms[1], reverse=reverse,
                   output_equal=checks[0], output_finite=checks[1],
                   state_equal=checks[2], state_finite=checks[3], ok=all(checks),
                   output_dtype=str(b[0].dtype), state_dtype=str(b[1].dtype))


def attach(runner, mode, root, every):
    import torch
    from vllm.third_party.flash_linear_attention.ops.l2norm import l2norm_fwd
    from vllm_ascend.device import device_op
    from vllm_ascend.ops import gdn

    need(torch.distributed.get_world_size() == 4, "expected TP4")
    rank = torch.distributed.get_rank()
    owner = gdn.DeviceOperator
    need(owner is device_op.BaseDeviceAdaptor, "only the standard device adaptor is supported")
    original = owner.fla_gdn_prefill
    native_sha = dict(device_op=digest(device_op.__file__), gdn=digest(gdn.__file__),
                      norm=digest(inspect.getsourcefile(l2norm_fwd)))
    need(native_sha["device_op"] == PINS["device_op"] and native_sha["gdn"] == PINS["gdn"]
         and native_sha["norm"] in PINS["norm"], "native implementation changed")
    need(inspect.unwrap(original).__module__ == device_op.__name__, "conflicting FLA hook")
    file = (root / f"gdn-prefill-{rank}.jsonl").open("x", encoding="utf-8", buffering=1)

    def emit(event, **fields):
        print(json.dumps(dict(event=event, rank=rank, **fields), separators=(",", ":")), file=file)

    emit("init", mode=mode, every=every, native=native_sha, plugin=digest(__file__),
         pid=os.getpid(), norm=l2norm_fwd.__module__)
    step = None
    sequence = eligible = 0
    run = runner.execute_model

    @wraps(original)
    def adapter(q, k, v, g, beta, initial_state, scale, prebuilt_meta, fused_fwd):
        nonlocal eligible
        args = (q, k, v, g, beta, initial_state, scale, prebuilt_meta, fused_fwd)
        if step is None:
            return original(*args)
        step["calls"] += 1
        why = bypass_reason(torch, q, k, v, g, beta, initial_state, prebuilt_meta)
        if why:
            skips = step["skips"]
            skips[why] = skips.get(why, 0) + 1
            return original(*args)
        eligible += 1
        step["eligible"] += 1
        if step["eligible"] == 1:
            step.update(q=list(q.shape), v=list(v.shape), strides=[list(x.stride()) for x in (q,k,v)],
                        views=[x.transpose(1, 2).is_contiguous() for x in (q,k,v)])
        if mode == "observe":
            return original(*args)

        def trial():
            return head_first(torch, l2norm_fwd, *args)

        step["taken"] += 1
        if mode == "verify" and (eligible - 1) % every == 0:
            # Both paths transpose into a new state buffer before FLA. Neither
            # path advances the live state. The outer caller scatters once.
            answer, report = paired(torch, lambda: original(*args), trial,
                                    bool(((eligible - 1) // every) % 2))
            emit("pair", step=sequence, call=step["calls"], eligible_id=eligible,
                 rows=q.shape[1], **report)
            need(report["ok"], "output/state mismatch or non-finite values")
            step["checked"] += 1
            return answer
        return trial()

    @wraps(run)
    def execute(scheduler_output, *args, **kwargs):
        nonlocal step, sequence
        counts = scheduler_output.num_scheduled_tokens
        if not any(n > 2 for n in counts.values()):
            return run(scheduler_output, *args, **kwargs)
        sequence += 1
        need(step is None, "overlapping worker steps")
        step = dict(step=sequence, scheduled=sum(counts.values()), requests=len(counts),
                    spec=len(scheduler_output.scheduled_spec_decode_tokens or {}),
                    calls=0, eligible=0, taken=0, checked=0, skips={}, returned=False)
        try:
            result = run(scheduler_output, *args, **kwargs)
            step["returned"] = True
            return result
        finally:
            emit("step", **step)
            step = None

    owner.fla_gdn_prefill = staticmethod(adapter)
    runner.execute_model = execute


def register():
    mode = os.environ.get("GDN_PREFILL_MODE")
    if not mode:
        return
    need(mode in ("observe", "verify", "candidate"), "invalid mode")
    root = Path(os.environ.get("GDN_PREFILL_OUT", ""))
    every = int(os.environ.get("GDN_PREFILL_EVERY", "1"))
    need(root.is_absolute() and every >= 1, "absolute receipt directory and positive stride required")
    need(all(version(n).split("+")[0] == "0.30.0" for n in ("vllm", "vllm-ascend")),
         "expected vLLM and Ascend 0.30.0")
    from vllm_ascend.worker.worker import NPUWorker
    load = NPUWorker.load_model
    if getattr(load, "_gdn_prefill_probe", False):
        return

    @wraps(load)
    def load_model(worker, *args, **kwargs):
        model = load(worker, *args, **kwargs)
        root.mkdir(mode=0o700, exist_ok=True)
        attach(worker.model_runner, mode, root, every)
        return model

    load_model._gdn_prefill_probe = True
    NPUWorker.load_model = load_model
