"""VTC-inspired GDN placement, live metadata variant of the pinned parent.
MTP3 candidate. Base 0.3.0 module SHA-256 dd2cb699602037f90ecccd13688493c781285801067102571d4cdf21e943aedc.

The plugin selects the VTC shape guard once per worker. One JSONL receipt per TP rank. Only change
the merge after both native branches have completed. Never retry a kernel.
"""
import ast
from collections import Counter
from .device import binding
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
import re
import sys
from threading import get_ident


PINS = {
    "gdn.py": "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "gdn_attn_builder.py": "66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
    "patch_qwen3_5.py": "d03acb92eb9f42070bb3097d4ec5536fdaa12e8fb7ab19932b83bda12bd45737",
    "qwen_gdn_linear_attn.py": "b80f8e6f3fff442fb880aebb3209c52f814f66490009f4ac4003de603576d10a",
    "forward_context.py": "cc1473477dcc7b762c3901b25cc7bf35c06a2c42f193136fed553abf6fe33f0e",
}
LAYERS = tuple(i for i in range(64) if i % 4 != 3)
MERGE = """
merged_out = torch.empty(
    (1, num_actual_tokens, *core_attn_out_spec.shape[2:]),
    dtype=core_attn_out_non_spec.dtype,
    device=core_attn_out_non_spec.device,
)
merged_out.index_copy_(1, spec_token_indx, core_attn_out_spec)
merged_out.index_copy_(1, non_spec_token_indx, core_attn_out_non_spec)
core_attn_out[:num_actual_tokens] = merged_out.squeeze(0)
"""
CONDITION = "spec_sequence_masks is not None and core_attn_out_non_spec is not None"
SITE = """
if _vtc22.accept(core_attn_out, core_attn_out_spec, core_attn_out_non_spec,
                 spec_token_indx, non_spec_token_indx, num_actual_tokens):
    if _vtc22.verify:
        _vtc22_ref = core_attn_out.clone()
        _vtc22_native()
    _vtc22.place(core_attn_out, core_attn_out_spec, core_attn_out_non_spec)
    if _vtc22.verify:
        _vtc22.compare(core_attn_out, _vtc22_ref)
        del _vtc22_ref
else:
    _vtc22_native()
"""


def need(ok, reason):
    if not ok:
        raise RuntimeError("VTC22 " + reason)


def digest(path):
    return sha256(Path(path).read_bytes()).hexdigest()


def compile_core(source, path, scope):
    """Reuse the original four statements for both fallback and oracle."""
    cls, = [c for c in ast.parse(source).body
            if isinstance(c, ast.ClassDef) and c.name == "AscendGatedDeltaNetAttention"]
    fn, = [f for f in cls.body if isinstance(f, ast.FunctionDef) and f.name == "_forward_core"]
    need(not fn.decorator_list and not fn.args.kwonlyargs and "_vtc22" not in ast.unparse(fn),
         "native signature")
    nodes = [node for node in ast.walk(fn) if isinstance(node, ast.If)
             and ast.unparse(node.test) == CONDITION]
    need(len(nodes) == 1, "ambiguous merge branch")
    node = nodes[0]
    need(ast.dump(ast.Module(body=node.body, type_ignores=[])) == ast.dump(ast.parse(MERGE)),
         "unreviewed merge statements")
    site = ast.parse(SITE).body[0]
    oracle = ast.parse(MERGE).body
    oracle[-1].targets[0].value.id = "_vtc22_ref"
    site.body[0].body[1:] = oracle
    site.orelse = node.body
    node.body = [site]
    fn.args.kwonlyargs.append(ast.arg(arg="_vtc22"))
    fn.args.kw_defaults.append(None)
    code = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    ns = {}
    exec(compile(code, str(path), "exec", dont_inherit=True), scope, ns)
    return ns["_forward_core"]


def inventory(table, donor, receiver, expected):
    # Same receiver contract as gdn_split_bound. The patch worker copies the
    # method to the Qwen class, so patching only the donor misses the hot path.
    need(donor is not receiver and donor._forward_core is receiver._forward_core is expected
         and donor.forward is receiver.forward, "changed class binding")
    result = {}
    for key, obj in table.items():
        if isinstance(obj, receiver):
            m = re.search(r"(?:^|\.)layers\.(\d+)\.", key)
            need(m and type(obj) is receiver and key == obj.prefix, "unverified receiver")
            i = int(m.group(1))
            need(i not in result and "_forward_core" not in vars(obj)
                 and obj._forward_core.__func__ is expected and obj.forward.__func__ is donor.forward,
                 "duplicate or overridden receiver")
            result[i] = obj
    need(sorted(result) == list(LAYERS), "missing live GDN layers")
    return result


def stamp(x):
    # Ordinary tensors have in-place mutation tracking. Inference tensors
    # instead rely on the pinned producer, immutable use and one-build scope.
    return (x.data_ptr(), x.shape, x.stride(), None if x.is_inference() else x._version)


def indices(meta):
    return getattr(meta, "spec_token_indx", None), getattr(meta, "non_spec_token_indx", None)


def mtp3_rows(amounts, spec):
    """Corroborate full-width speculative rows against this scheduler step.

    Partial drafts, folded tails and any scheduler/metadata disagreement stay
    native. The scheduler cannot prove the row order within either branch.
    That proof comes from prepare() reading the actual paired index vectors.
    """
    if not (0 < len(spec) < len(amounts) <= 32 and
            all(type(n) is int and n > 0 for n in amounts.values()) and
            all(isinstance(drafts, (list, tuple)) and len(drafts) == 3
                and amounts.get(req) == 4 for req, drafts in spec.items())):
        return None
    ordinary = [n for req, n in amounts.items() if req not in spec]
    if min(ordinary) <= 4 or sum(amounts.values()) > 8064:
        return None
    return len(spec), len(ordinary), 4 * len(spec), sum(ordinary)


def candidate(t, builder, meta, frame):
    depth = frame.get("depth", 1)
    if not (type(depth) is int and depth in (1, 3) and
            getattr(builder, "num_spec", None) == depth and getattr(meta, "num_prefills", 0)
            and getattr(meta, "num_spec_decodes", 0) and getattr(meta, "num_decodes", None) == 0
            and getattr(meta, "spec_sequence_masks", None) is not None):
        return None
    a, b = indices(meta)
    if not all(isinstance(x, t.Tensor) and x.ndim == 1 and x.dtype in (t.int32, t.int64)
               and x.is_contiguous() and x.numel() > 0 for x in (a, b)):
        return None
    s, p = a.numel(), b.numel()
    if depth == 3 and frame.get("mtp3") != (meta.num_spec_decodes, meta.num_prefills, s, p):
        return None
    if (s+p != frame["scheduled"] or s+p > 8064 or s+p != getattr(meta, "num_actual_tokens", None)
            or s != getattr(meta, "num_spec_decode_tokens", None)
            or p != getattr(meta, "num_prefill_tokens", None)
            or a.device != b.device or a.dtype != b.dtype):
        return None
    return (meta, a, b, s, p, (stamp(a), stamp(b)))


# sv64 layout sha256 023cc5e7df5aab47741e411c7199aceb5db3203cd8fd91e3d6fe0792358ae4fe
_VTC22_FULL48 = frozenset([(2, 7168, 0, 2), (2, 7296, 0, 2), (4, 7168, 0, 4), (4, 7296, 0, 4), (6, 7168, 0, 6), (6, 7296, 0, 6), (8, 7168, 0, 8), (8, 7296, 0, 8), (10, 7168, 0, 10), (10, 7296, 0, 10), (12, 7168, 0, 12), (12, 7296, 0, 12), (14, 7168, 0, 14), (14, 7296, 0, 14), (16, 7168, 0, 16), (16, 7296, 0, 16), (18, 128, 0, 18), (18, 1792, 0, 18), (18, 7168, 0, 18), (18, 7296, 0, 18), (20, 128, 0, 20), (20, 896, 0, 20), (20, 1792, 0, 20), (20, 2688, 0, 20), (20, 7168, 0, 20)])


def prepare(t, frame, live, receivers, layers, *, guarded):
    """Prove distinct live groups together on first use, with one host copy.

    A producer record alone is not proof. Only the exact metadata and original
    index objects installed on a real receiver can enter this batch. The log
    has a single shape, so groups with other valid layouts remain native.
    """
    frame["prepared"] = True
    pending = {}
    reject = frame["reject"]
    for obj in layers.values():
        if receivers.get(obj.prefix) is not obj:
            continue
        meta = live.get(obj.prefix)
        key = id(meta)
        if key in pending or key in reject:
            continue
        record = frame["built"].get(key)
        if record is None or record[1] is not meta:
            reject[key] = "identity" if frame["built"] else "no_builder"
            continue
        builder, _, a, b, reason = record
        if reason:
            reject[key] = reason
            continue
        x, y = indices(meta)
        if x is not a or y is not b:
            reject[key] = "stale"
            continue
        info = candidate(t, builder, meta, frame)
        if info is None:
            reject[key] = "unproven"
            continue
        if pending and (a.device, a.dtype) != common:
            reject[key] = "unproven"
            continue
        common = a.device, a.dtype
        pending[key] = info
    if not pending or frame["invalid"]:
        return
    need(frame["readbacks"] == 0 and len(pending) <= len(LAYERS), "unexpected proof batch")
    frame["readbacks"] += 1
    n = frame["scheduled"]
    banks = [idx for _, a, b, *_ in pending.values() for idx in (a, b)]
    data = t.cat(banks).view(len(pending), n).cpu().tolist()
    ordered = list(range(n))
    for (key, (meta, a, b, s, p, stamps)), idx in zip(pending.items(), data):
        if idx == ordered:
            offsets = (0, s)
        elif idx == ordered[p:] + ordered[:p]:
            offsets = (p, 0)
        else:
            reject[key] = "layout"
            continue
        shape = [s, p, *offsets]
        if frame["shape"] is not None and shape != frame["shape"]:
            reject[key] = "layout"
            continue
        frame["shape"] = shape
        if guarded and tuple(shape) not in _VTC22_FULL48:
            reject[key] = "unverified_shape"
            continue
        frame["plans"][key] = (meta, a, b, s, p, offsets, stamps)


def disjoint(out, tensors):
    def extent(x):
        storage = x.untyped_storage()
        start = storage.data_ptr()
        return start, start + storage.nbytes()
    try:
        left, right = extent(out)
        return left > 0 and right > left and all(
            0 < start < end and (end <= left or start >= right)
            for start, end in map(extent, tensors))
    except (RuntimeError, AttributeError):
        return False


class Merge:
    def __init__(self, t, plan, verify, frame=None):
        self.frame = frame
        self.t, self.plan, self.verify = t, plan, verify
        self.direct = False
        self.reason = "branch"
        self.flags = None

    def accept(self, out, spec, other, a, b, n):
        t = self.t
        _, idx, rest, s, p, offsets, stamps = self.plan
        self.reason = "stale"
        if self.frame is not None and self.frame["invalid"]:
            return False
        self.reason = "index"
        if (type(n) is not int or n != s+p or not (s > 0 and p > 0 and n <= 8064)
                or offsets not in ((0, s), (p, 0)) or a is not idx or b is not rest
                or (stamp(a), stamp(b)) != stamps):
            return False
        self.reason = "geometry"
        if not (all(isinstance(x, t.Tensor) and x.dtype == t.bfloat16 and x.device == a.device
                    and not x.requires_grad for x in (out, spec, other))
                and out.ndim == 3 and out.is_contiguous() and len(out) >= n
                and spec.shape == (1, s, *out.shape[1:]) and other.shape == (1, p, *out.shape[1:])):
            return False
        self.reason = "alias"
        return disjoint(out, (a, b, spec, other))

    def place(self, out, spec, other):
        _, _, _, s, p, (off_s, off_p), _ = self.plan
        out.narrow(0, off_s, s).copy_(spec.squeeze(0))
        out.narrow(0, off_p, p).copy_(other.squeeze(0))
        self.direct = True

    def compare(self, out, ref):
        t = self.t
        n = self.plan[3] + self.plan[4]
        # Check the padding by bit pattern as well, but require finite values
        # only for valid output rows. Padding can contain arbitrary old bits.
        self.flags = ((out.view(t.int16) == ref.view(t.int16)).all()
                      & t.isfinite(out[:n]).all())


def bind(t, runner, table, donor, receiver, builder, get_context, patched, emit, verify,
         host_builder=None, *, guarded, depth=1):
    native = donor._forward_core
    layers = inventory(table, donor, receiver, native)
    by_name = {v.prefix: k for k, v in layers.items()}
    build, run = builder.build, runner.execute_model
    valid_builders = (builder,)
    if host_builder is not None:
        need(host_builder.__bases__ == (builder,) and "build" not in vars(host_builder)
             and host_builder.build is build and host_builder.build_device_chunk_metadata is False,
             "changed host builder")
        valid_builders += (host_builder,)
    frame = None
    counter = 0

    @wraps(build)
    def metadata(self, *args, **kwargs):
        active = frame
        # A build may overwrite buffers even when returning another metadata
        # object. Invalidate before invoking it, including exceptional exits.
        if active is not None and (active["prepared"] or active["thread"] != get_ident()):
            active["invalid"] = True
            active["plans"].clear()
        meta = build(self, *args, **kwargs)
        if active is not None and active is frame and not active["invalid"]:
            old = active["built"].get(id(meta))
            reason = None
            if (type(self) not in valid_builders or getattr(self.build, "__func__", None) is not metadata
                    or (old and (old[0] is not self or old[-1]))):
                reason = "stale"
            elif t.npu.is_current_stream_capturing():
                reason = "capture"
            active["built"][id(meta)] = (self, meta, *indices(meta), reason)
        return meta

    @wraps(native)
    def checked(self, *args, **kwargs):
        if frame is None or frame["thread"] != get_ident():
            return native(self, *args, **kwargs)
        i = by_name.get(self.prefix)
        if i is None or layers[i] is not self:
            return native(self, *args, **kwargs)
        frame["calls"].append(i)
        def fallback(reason):
            frame["fallback"][reason] += 1
            return native(self, *args, **kwargs)
        if t.npu.is_current_stream_capturing():
            return fallback("capture")
        if frame["invalid"]:
            return fallback("stale")
        ctx = get_context()
        live = getattr(ctx, "attn_metadata", None)
        receivers = getattr(ctx, "no_compile_layers", None)
        if not (isinstance(live, dict) and isinstance(receivers, dict)
                and receivers.get(self.prefix) is self):
            return fallback("identity")
        meta = live.get(self.prefix)
        record = frame["built"].get(id(meta))
        if record is None or record[1] is not meta:
            return fallback("identity" if frame["built"] else "no_builder")
        if record[-1]:
            return fallback(record[-1])
        a, b = indices(meta)
        if a is not record[2] or b is not record[3]:
            return fallback("stale")
        if not frame["prepared"]:
            prepare(t, frame, live, receivers, layers, guarded=guarded)
        if frame["invalid"]:
            return fallback("stale")
        plan = frame["plans"].get(id(meta))
        if plan is None:
            return fallback(frame["reject"].get(id(meta), "identity"))
        if live.get(self.prefix) is not plan[0] or receivers.get(self.prefix) is not self:
            return fallback("identity")
        move = Merge(t, plan, verify, frame)
        result = patched(self, *args, **kwargs, _vtc22=move)
        if move.direct:
            frame["hits"].append(i)
            if verify:
                frame["checks"].append(move.flags)
        else:
            frame["fallback"][move.reason] += 1
        return result

    @wraps(run)
    def execute(scheduler_output, *args, **kwargs):
        nonlocal frame, counter
        amounts = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens or {}
        # At K=3 ordinary speculative decode alone schedules up to four
        # rows per request. Never open a metadata frame for pure decode.
        if (not spec or depth not in (1, 3) or
                not any(n > depth + 1 for n in amounts.values())):
            return run(scheduler_output, *args, **kwargs)
        widths = mtp3_rows(amounts, spec) if depth == 3 else None
        if depth == 3 and widths is None:
            return run(scheduler_output, *args, **kwargs)
        need(frame is None, "overlapping worker calls")
        counter += 1
        frame = dict(thread=get_ident(), scheduled=sum(amounts.values()), shape=None,
                     depth=depth, mtp3=widths,
                     prepared=False, invalid=False, built={}, plans={}, reject={},
                     calls=[], hits=[], fallback=Counter(), checks=[], readbacks=0)
        try:
            result = run(scheduler_output, *args, **kwargs)
            flags = frame["checks"]
            bad = []
            if flags:
                bad = [i for i, ok in zip(frame["hits"], t.stack(flags).tolist()) if not ok]
            emit("mixed", step=counter, failed=bad, checked=len(flags),
                 requests=len(amounts), spec=len(spec), **{
                k:frame[k] for k in ("scheduled", "shape", "calls", "hits", "fallback", "readbacks")})
            need(not bad and (not verify or len(flags) == len(frame["hits"])), "merge mismatch")
            return result
        except Exception as exc:
            emit("failure", step=counter, error=type(exc).__name__)
            raise
        finally:
            frame = None

    builder.build = metadata
    donor._forward_core = receiver._forward_core = checked
    runner.execute_model = execute
    inventory(table, donor, receiver, checked)


def attach(worker, mode, root, *, guarded):
    import torch
    from vllm import forward_context
    from vllm.model_executor.layers.mamba.gdn import qwen_gdn_linear_attn as target
    from vllm_ascend.ops import gdn, gdn_attn_builder
    from vllm.distributed import get_pcp_group, get_tp_group
    patch = sys.modules.get("vllm_ascend.patch.worker.patch_qwen3_5")
    receiver = target.QwenGatedDeltaNetAttention
    donor = gdn.AscendGatedDeltaNetAttention
    builder = gdn_attn_builder.AscendGDNAttentionMetadataBuilder
    need(patch is not None and patch._GDN_PATCH_TARGET is receiver, "Qwen worker patch not loaded")
    modules = (target, patch, forward_context, gdn, gdn_attn_builder)
    hashes = {Path(m.__file__).name: digest(m.__file__) for m in modules}
    need(hashes == PINS, "unreviewed native source")
    need(donor._forward_core.__globals__ is vars(gdn) and builder.build.__globals__ is vars(gdn_attn_builder),
         "overlapping GDN hooks")
    patched = compile_core(Path(gdn.__file__).read_bytes(), gdn.__file__, vars(gdn))
    need(get_pcp_group().world_size == 1, "expected PCP1")
    rank, logical, actual = binding(torch, get_tp_group(), worker.model_runner.device)
    root.mkdir(exist_ok=True, parents=True, mode=0o700)
    need(not root.is_symlink() and (root.stat().st_mode & 0o077) == 0, "private output directory")
    log = (root / f"vtc22-{rank}.jsonl").open("x", encoding="utf-8", buffering=1)

    def emit(event, **fields):
        print(json.dumps(dict(event=event, rank=rank, **fields), separators=(",", ":")), file=log)

    depth = getattr(getattr(worker.vllm_config, "speculative_config", None),
                    "num_speculative_tokens", None)
    emit("init", mode=mode, sha=digest(__file__), native=hashes, pid=os.getpid(), depth=depth,
         physical=actual, logical=logical)
    bind(torch, worker.model_runner, worker.vllm_config.compilation_config.static_forward_context,
         donor, receiver, builder, forward_context.get_forward_context, patched, emit, mode == "verify",
         gdn_attn_builder.AscendGDNHostMetadataBuilder, guarded=guarded, depth=depth)
    emit("bound", layers=list(LAYERS))


def register(mode, root, *, guarded):
    mode = os.getenv("VTC22_MODE") if mode is None else mode
    if not mode:
        return
    root = Path(os.getenv("VTC22_DIR", "") if root is None else root)
    need(mode in ("verify", "measure") and root.is_absolute(), "mode and absolute output path required")
    need(all(version(n).split("+")[0] == "0.30.0" for n in ("vllm", "vllm-ascend")),
         "expected vLLM and Ascend 0.30.0")
    from vllm_ascend.worker.worker import NPUWorker
    load = NPUWorker.load_model
    if getattr(load, "_vtc22", None) == (mode, root, guarded):
        return
    need(not any(getattr(load, key, False) for key in
                 ("_vtc22", "_gdn_candidate", "_gdn_prefill_probe", "_gdn_split_bound",
                  "_gdn_split_probe", "_gdn21")), "overlapping GDN plugins")

    @wraps(load)
    def load_model(worker, *args, **kwargs):
        result = load(worker, *args, **kwargs)
        attach(worker, mode, root, guarded=guarded)
        return result

    load_model._vtc22 = (mode, root, guarded)
    NPUWorker.load_model = load_model
