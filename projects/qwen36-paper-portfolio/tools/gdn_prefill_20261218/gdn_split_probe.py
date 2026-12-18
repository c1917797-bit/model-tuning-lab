"""Transactional mixed MTP1 GDN row splits and output placement on 0.30.

No operator, model, scheduler or state replacement. Compile just the
reviewed upstream method in memory, replacing its three data-movement sites.
"""
import ast
from functools import wraps
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path


PINS = {
    "gdn.py": "5e3b0fb0d9fd71bdcf64fdd5f0e182f12041e291b0122b638613ada2f53224ed",
    "gdn_attn_builder.py": "66c1475836292660b6502cfcfc08f8a0dcd3e25f4941dcec11d6db0baa96987a",
}


def need(condition, reason):
    if not condition:
        raise RuntimeError("GDN split: " + reason)


def edits(function):
    """Match complete assignment groups. Leave every side-effecting call in place."""
    need(not function.decorator_list and not function.args.kwonlyargs, "unexpected core signature")
    function.args.kwonlyargs.append(ast.arg(arg="_moves"))
    function.args.kw_defaults.append(None)
    hits = []
    for node in list(ast.walk(function)):
        if not isinstance(node, ast.If):
            continue
        for branch in [node.body, node.orelse]:
            if not branch:
                continue
            first = ast.unparse(branch[0])
            if first.startswith("mixed_qkv_spec = mixed_qkv.index_select("):
                need(len(branch) == 2, "QKV block")
                new = "mixed_qkv_spec, mixed_qkv_non_spec = _moves.split(mixed_qkv, 0)"
                hits.append("qkv")
            elif first.startswith("g_spec = g.index_select("):
                need(len(branch) == 4, "gating block")
                new = ("g_spec, g_non_spec = _moves.split(g, 1)\n"
                       "beta_spec, beta_non_spec = _moves.split(beta, 1)")
                hits.append("gates")
            elif first.startswith("merged_out = torch.empty("):
                need(len(branch) == 4 and "merged_out.squeeze(0)" in ast.unparse(branch[-1]), "merge block")
                new = "_moves.merge(core_attn_out, core_attn_out_spec, core_attn_out_non_spec)"
                hits.append("merge")
            else:
                continue
            replacement = ast.parse(new).body
            ast.increment_lineno(replacement[0], branch[0].lineno - 1)
            branch[:] = replacement
    need(sorted(hits) == ["gates", "merge", "qkv"], "incomplete transformation")
    return ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))


def source(ops):
    sources = {}
    for name, pin in PINS.items():
        raw = (ops / name).read_bytes()
        need(sha256(raw).hexdigest() == pin, "source changed: " + name)
        sources[name] = raw
    cls, = [x for x in ast.parse(sources["gdn.py"]).body
            if isinstance(x, ast.ClassDef) and x.name == "AscendGatedDeltaNetAttention"]
    fn, = [x for x in cls.body if isinstance(x, ast.FunctionDef) and x.name == "_forward_core"]
    return compile(edits(fn), str(ops / "gdn.py"), "exec", dont_inherit=True)


def partition(flags, spec, other):
    """Stable argsort of a two-run boolean mask gives the two original intervals.

    Native repeat_interleave expands each request by a nonnegative length.
    Within each run that cannot introduce another transition, even with zero
    lengths. The *actual* lengths come from the builder's index lengths.
    """
    if spec < 1 or other < 1 or not any(flags) or all(flags):
        return None
    if sum(a != b for a,b in zip(flags, flags[1:])) != 1:
        return None
    return (0, spec) if flags[0] else (other, 0)


def plan(builder, meta):
    if not (meta.num_prefills and meta.num_spec_decodes and not meta.num_decodes
            and meta.spec_sequence_masks is not None and builder.num_spec == 1):
        return None
    n = meta.spec_sequence_masks.numel()
    cpu = builder.spec_sequence_masks_cpu[:n]
    if cpu.device.type != "cpu":
        return None
    flags = cpu.tolist()
    s, p = meta.spec_token_indx.numel(), meta.non_spec_token_indx.numel()
    if (len(flags) != n or sum(flags) != meta.num_spec_decodes or s+p != meta.num_actual_tokens
            or s != meta.num_spec_decode_tokens or p != meta.num_prefill_tokens or min(s,p) <= 0):
        return None
    return (s, p, partition(flags, s, p))


def equal(t, x, y, label):
    need(x.shape == y.shape and x.dtype == y.dtype and x.device == y.device, label + " ABI")
    need(x.dtype in (t.bfloat16, t.float32), label + " dtype")
    integer = t.int16 if x.dtype == t.bfloat16 else t.int32
    need(t.equal(x.contiguous().view(integer), y.contiguous().view(integer)), label + " bit mismatch")


class Moves:
    def __init__(self, t, meta, info, verify):
        self.t, self.verify = t, verify
        s, p, self.starts = info
        self.lengths = (s,p)
        self.indices = (meta.spec_token_indx, meta.non_spec_token_indx)
        self.splits = self.views = self.merges = 0
        if verify and self.starts is not None:
            for index, start, count in zip(self.indices, self.starts, self.lengths):
                expected = t.arange(start, start+count, dtype=index.dtype, device=index.device)
                need(t.equal(expected, index), "CPU partition differs from native token index")

    def split(self, x, dim):
        if self.starts is None:
            return tuple(x.index_select(dim, i) for i in self.indices)
        parts = []
        for off, length, indices in zip(self.starts, self.lengths, self.indices):
            part = x.narrow(dim, off, length)
            self.views += int(part.is_contiguous())
            # QKV may be a strided split of QKVZ. The native convolution
            # requires a dense input. No reshape or state mutation here.
            part = part.contiguous()
            if self.verify:
                equal(self.t, part, x.index_select(dim, indices), f"split {self.splits}")
            parts.append(part)
            self.splits += 1
        return tuple(parts)

    def merge(self, out, spec, prefill):
        n = sum(self.lengths)
        target = out[:n].unsqueeze(0)
        if self.verify or out.dtype != prefill.dtype:
            scratch = self.t.empty(target.shape, dtype=prefill.dtype, device=prefill.device)
            for i, part in zip(self.indices, (spec, prefill)):
                scratch.index_copy_(1, i, part)
            if out.dtype != prefill.dtype:
                target.copy_(scratch)
                return
            reference = out.clone()
            reference[:n] = scratch.squeeze(0)
        for j, part in enumerate((spec, prefill)):
            if self.starts is None:
                target.index_copy_(1, self.indices[j], part)
            else:
                target.narrow(1, self.starts[j], self.lengths[j]).copy_(part)
        if self.verify:
            # Include untouched padding. Only this speculative-only scratch
            # and the output are compared. Never replay a stateful layer.
            equal(self.t, out, reference, "merge + padding")
        self.merges += 1

def attach(worker, mode, root, every):
    import torch
    from vllm_ascend.ops import gdn, gdn_attn_builder
    from vllm.distributed import get_pcp_group
    from vllm.forward_context import get_forward_context

    need(torch.distributed.get_world_size() == 4 and get_pcp_group().world_size == 1, "TP4, PCP1")
    ops = Path(gdn.__file__).resolve().parent
    need(Path(gdn_attn_builder.__file__).resolve() == ops / "gdn_attn_builder.py", "builder origin")
    cls = gdn.AscendGatedDeltaNetAttention
    builder = gdn_attn_builder.AscendGDNAttentionMetadataBuilder
    original = cls._forward_core
    build = builder.build
    need(original.__globals__ is vars(gdn) and build.__globals__ is vars(gdn_attn_builder),
         "install before any core or builder profiler")
    namespace = {}
    exec(source(ops), original.__globals__, namespace)
    patched = namespace["_forward_core"]
    rank = torch.distributed.get_rank()
    root.mkdir(mode=0o700, exist_ok=True)
    file = (root / f"gdn-split-{rank}.jsonl").open("x", encoding="utf-8", buffering=1)

    def emit(event, **details):
        print(json.dumps(dict(event=event, rank=rank, **details), separators=(",",":")), file=file)

    emit("init", mode=mode, every=every, sha=sha256(Path(__file__).read_bytes()).hexdigest(),
         pid=os.getpid(), native=PINS)
    runner = worker.model_runner
    run = runner.execute_model
    step = None
    sequence = 0
    calls = {"contiguous":0, "interleaved":0}

    @wraps(build)
    def metadata(self, *args, **kwargs):
        meta = build(self, *args, **kwargs)
        if step is not None:
            meta._gdn_split_plan = plan(self, meta)
        return meta

    @wraps(original)
    def core(self, *args, **kwargs):
        if step is None:
            return original(self, *args, **kwargs)
        table = get_forward_context().attn_metadata
        meta = table.get(self.prefix) if isinstance(table, dict) else None
        info = getattr(meta, "_gdn_split_plan", None)
        if info is None:
            step["fallback"] += 1
            return original(self, *args, **kwargs)
        route = "contiguous" if info[2] is not None else "interleaved"
        calls[route] += 1
        step[route] += 1
        if mode == "observe":
            return original(self, *args, **kwargs)
        verify = mode == "verify" and (calls[route]-1) % every == 0
        # No retry after entering the method. If an assertion fails, stop:
        # convolution/GDN may already have advanced the live cache.
        try:
            moves = Moves(torch, meta, info, verify)
            result = patched(self, *args, _moves=moves, **kwargs)
            need(moves.splits == (0 if info[2] is None else 6), "split count")
            if moves.merges == 0:
                step["merge_fallback"] += 1
            step["row_splits"] += moves.splits
            step["views"] += moves.views
            step["direct_merges"] += moves.merges
            step["checked"] += int(verify and moves.merges == 1)
            step["checked_splits"] += moves.splits if verify else 0
            return result
        except Exception as exc:
            emit("failure", step=sequence, layer=self.prefix, route=route, error=type(exc).__name__)
            raise

    @wraps(run)
    def execute(scheduler_output, *args, **kwargs):
        nonlocal step, sequence
        scheduled = scheduler_output.num_scheduled_tokens
        spec = scheduler_output.scheduled_spec_decode_tokens or {}
        if not spec or not any(n > 2 for n in scheduled.values()):
            return run(scheduler_output, *args, **kwargs)
        sequence += 1
        need(step is None, "parallel forward not supported")
        step = dict(step=sequence, requests=len(scheduled), scheduled=sum(scheduled.values()),
                    spec=len(spec), contiguous=0, interleaved=0, fallback=0, merge_fallback=0,
                    row_splits=0, views=0, direct_merges=0, checked=0, checked_splits=0,
                    returned=False)
        try:
            result = run(scheduler_output, *args, **kwargs)
            step["returned"] = True
            return result
        finally:
            emit("mixed", **step)
            step = None

    builder.build = metadata
    cls._forward_core = core
    runner.execute_model = execute


def register():
    mode = os.environ.get("GDN_SPLIT_MODE")
    if not mode:
        return
    root = Path(os.environ.get("GDN_SPLIT_OUT", ""))
    every = int(os.environ.get("GDN_SPLIT_EVERY", "1"))
    need(mode in ("verify", "candidate", "observe") and root.is_absolute() and every >= 1,
         "mode, absolute receipt directory and stride")
    need(all(version(n).split("+")[0] == "0.30.0" for n in ("vllm","vllm-ascend")),
         "expected vLLM and Ascend 0.30.0")
    from vllm_ascend.worker.worker import NPUWorker
    load = NPUWorker.load_model
    if getattr(load, "_gdn_split_probe", False):
        return

    @wraps(load)
    def load_model(worker, *args, **kwargs):
        result = load(worker, *args, **kwargs)
        attach(worker, mode, root, every)
        return result

    load_model._gdn_split_probe = True
    NPUWorker.load_model = load_model

def self_test():
    from types import SimpleNamespace
    import numpy as np

    class Buffer(np.ndarray):
        device = "cpu"

        def narrow(self, dim, offset, length):
            select = [slice(None)] * self.ndim
            select[dim] = slice(offset, offset+length)
            return self[tuple(select)]

        def index_select(self, dim, index):
            return self.take(index, axis=dim)

        def index_copy_(self, dim, index, value):
            need(dim == 1, "test merge axis")
            self[:,index] = value

        def copy_(self, src):
            self[...] = src

        def is_contiguous(self):
            return self.flags.c_contiguous

        def contiguous(self):
            return np.ascontiguousarray(self).view(Buffer)

        def unsqueeze(self, dim):
            return np.expand_dims(self, dim)

        def clone(self):
            return self.copy()

    t = SimpleNamespace(bfloat16=np.float16, float32=np.float32, int16=np.int16,
                        int32=np.int32, equal=np.array_equal,
                        arange=lambda a,b,dtype,device: np.arange(a,b,dtype=dtype),
                        empty=lambda shape,dtype,device: np.empty(shape,dtype=dtype).view(Buffer))
    rng = np.random.default_rng(42)
    for flags, lengths in [([1,1,0],[2,1,11]), ([0,1,1],[9,2,2]),
                           ([1,0,1,0],[1,8,2,13]), ([1,0,0],[2,0,4])]:
        mask = np.repeat(flags, lengths)
        idx = [np.flatnonzero(mask == bit).astype("i4").view(Buffer) for bit in (1,0)]
        meta = SimpleNamespace(spec_token_indx=idx[0], non_spec_token_indx=idx[1])
        offsets = partition(flags, len(idx[0]), len(idx[1]))
        info = len(idx[0]), len(idx[1]), offsets
        moves = Moves(t, meta, info, True)
        n = len(mask)
        for i in range(3):
            shape = (n,12) if i == 0 else (1,n,4)
            x = rng.normal(size=shape).astype("f4" if i == 1 else "f2").view(Buffer)
            if not i:
                x = x[:,:8]  # strided split of a packed projection
            parts = moves.split(x, int(i>0))
            for part, index in zip(parts, idx):
                need(part.is_contiguous() and np.array_equal(part,x.take(index,axis=int(i>0))), "split")
        y = rng.normal(size=(1,n,3,4)).astype("f2").view(Buffer)
        out = np.full((n+3,3,4), 17, dtype="f2").view(Buffer)
        moves.merge(out, y[:,idx[0]], y[:,idx[1]])
        need(np.array_equal(out[:n], y[0]) and np.all(out[n:] == 17), "padding overwritten")
        need(moves.splits == (0 if offsets is None else 6) and moves.merges == 1, "coverage")
        if offsets is not None:
            meta.spec_token_indx = idx[0][::-1]
            try:
                Moves(t, meta, info, True)
            except RuntimeError as err:
                need("partition differs" in str(err), "wrong reason")
            else:
                raise RuntimeError("stale index accepted")
    need(partition([False,True,False], 2,7) is None, "interleaved")
    need(partition([True,False], 2,7) == (0,2), "spec first")
    need(partition([False,True], 2,7) == (7,0), "prefill first")
    print("PASS CPU only: two orders, interleaving, strided split, zero rows, padding, stale index")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--check-source", type=Path, help="directory containing gdn.py and gdn_attn_builder.py")
    args = parser.parse_args()
    if args.check_source:
        source(args.check_source)
        print("PASS pinned mixed GDN three-site compilation")
    if args.self_test:
        self_test()
    if not (args.check_source or args.self_test):
        parser.error("select an offline check")
