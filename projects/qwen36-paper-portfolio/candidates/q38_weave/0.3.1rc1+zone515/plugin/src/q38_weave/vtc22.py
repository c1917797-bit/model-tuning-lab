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
_VTC22_FULL48 = frozenset([(2, 7168, 0, 2), (2, 7296, 0, 2), (4, 7168, 0, 4), (4, 7296, 0, 4), (6, 7168, 0, 6), (6, 7296, 0, 6), (8, 7168, 0, 8), (8, 7296, 0, 8), (10, 7168, 0, 10), (10, 7296, 0, 10), (12, 7168, 0, 12), (12, 7296, 0, 12), (14, 7168, 0, 14), (14, 7296, 0, 14), (16, 7168, 0, 16), (16, 7296, 0, 16), (18, 128, 0, 18), (18, 1792, 0, 18), (18, 7168, 0, 18), (18, 7296, 0, 18), (20, 128, 0, 20), (20, 896, 0, 20), (20, 1792, 0, 20), (20, 2688, 0, 20), (20, 7168, 0, 20), (28, 7168, 0, 28), (32, 7168, 0, 32), (36, 7168, 0, 36), (32, 7296, 0, 32), (24, 7168, 0, 24), (28, 7296, 0, 28)])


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


"""Diagnostic-only full-width native RGR control. Never commit its outputs."""


def oracle414(t, native, q, k, v, cache, *, g, beta, scale, M, a, lens,
              other=(), flat=None):
    """Run before the real recurrence, once, on an independent four-lane cache.

    The caller proves the request-to-state mapping and previous accepted depth
    after any migration. M is the full [requests, 4] table in spec order.
    lens contains this step's widths without a leading zero. Optional other
    and flat are active non-spec slots and the real compact write table.
    Return packed BF16 outputs and FP32 post-states in the original row order.
    The caller must test both finiteness and bit equality independently.
    """
    from math import isfinite

    def require(ok, label):
        if not ok:
            raise ValueError("oracle414 " + label)

    def integers(x, rank):
        if isinstance(x, t.Tensor):
            require(x.ndim == rank and x.dtype in (t.int32, t.int64), "metadata ABI")
            x = x.detach().tolist()
        require(isinstance(x, (list, tuple)), "metadata sequence")
        if rank == 2:
            return [integers(row, 1) for row in x]
        require(all(type(j) is int for j in x), "metadata integer")
        return list(x)

    table = integers(M, 2)
    depths = integers(a, 1)
    widths = integers(lens, 1)
    plain = set(integers(other, 1))
    count = len(table)
    require(1 <= count <= 32 and len(depths) == len(widths) == count
            and all(len(row) == 4 for row in table)
            and all(1 <= j <= 4 for j in depths + widths), "spec geometry")
    require(callable(native) and type(scale) in (int, float)
            and isfinite(scale) and scale > 0, "native ABI")
    require(isinstance(cache, t.Tensor) and cache.ndim == 4
            and cache.dtype == t.float32, "cache ABI")
    device = cache.device
    # Allow tiny head dimensions only in CPU stand-in tests.
    dim = cache.shape[-1] if device.type == "cpu" else 128
    cell = (12, dim, dim)
    require(0 < dim <= 128 and tuple(cache.shape[1:]) == cell
            and tuple(cache.stride()[1:]) == (dim * dim, dim, 1)
            and cache.stride(0) >= 12 * dim * dim, "cache geometry")
    total = sum(widths)
    for x, tail, dtype in ((q, (4, dim), t.bfloat16), (k, (4, dim), t.bfloat16),
                           (v, (12, dim), t.bfloat16), (g, (12,), t.float32),
                           (beta, (12,), t.bfloat16)):
        require(isinstance(x, t.Tensor) and x.device == device and x.dtype == dtype
                and tuple(x.shape) == (total, *tail), "input geometry")

    writes = {}
    reads = []
    expand = []
    keep = []
    for i, (row, depth, width) in enumerate(zip(table, depths, widths)):
        # A previous accepted depth can exceed this step's active write width.
        reads.append(row[depth - 1])
        for slot in row[:width]:
            require(slot not in writes, "duplicate write")
            writes[slot] = i
        start = len(keep)
        expand.extend(start + min(j, width - 1) for j in range(4))
        keep.extend(4 * i + j for j in range(width))
    require(all(0 < slot < len(cache) and slot not in plain
                for slot in set(writes).union(reads)), "slot range or plain collision")
    require(len(set(reads)) == count and
            all(writes.get(slot, i) == i for i, slot in enumerate(reads)), "read owner")
    if flat is not None:
        require(integers(flat, 1) == list(writes), "compact write order")

    def ints(values):
        return t.tensor(values, dtype=t.int32, device=device)

    with t.no_grad():
        # Keep slot zero reserved. Copy only the proven read row of each
        # request. In particular never densify a strided hybrid cache.
        state = t.zeros((1 + 4 * count, *cell), dtype=t.float32, device=device)
        for i, slot in enumerate(reads):
            state[4 * i + depths[i]].copy_(cache[slot])
        padded = t.tensor(expand, dtype=t.int64, device=device)
        valid = t.tensor(keep, dtype=t.int64, device=device)
        xq, xk, xv, xg, xb = (t.index_select(x, 0, padded).contiguous()
                              for x in (q, k, v, g, beta))
        out = native(xq, xk, xv, state, g=xg, beta=xb, scale=scale,
                     actual_seq_lengths=ints([0] + [4] * count),
                     ssm_state_indices=ints(list(range(1, 4 * count + 1))),
                     num_accepted_tokens=ints(depths))
        require(isinstance(out, t.Tensor) and out.dtype == t.bfloat16
                and out.device == device and tuple(out.shape) == (4 * count, 12, dim),
                "native return ABI")
        return t.index_select(out, 0, valid), t.index_select(state, 0, valid + 1)


class _Route415:
    def __init__(self,t,native,context,info):
        from types import FunctionType
        self.t,self.native,self.context,self.info=t,native,context,info
        self.op=native.__globals__["recurrent_gated_delta_rule"]
        self.patched=FunctionType(native.__code__,dict(native.__globals__,recurrent_gated_delta_rule=self.rgr),
                                  native.__name__,native.__defaults__,native.__closure__)
        self.patched.__kwdefaults__=native.__kwdefaults__
        self.live=None
        self.step=0
        self.log=None

    def begin(self,runner,forward):
        if self.live is not None or self.t.npu.is_current_stream_capturing():return forward()
        b=runner.input_batch
        d=len(b.req_ids)
        # Single-sequence execution has no inter-request packing. Keep it native.
        if not 2<=d<=32:return forward()
        q=runner.query_start_loc.np
        n=int(q[d])
        # Only partial rows of real decode requests can have a previous
        # accepted depth beyond the new query width.
        if not any(1<=int(q[i+1]-q[i])<4 and int(b.num_prompt_tokens[i])>0 and
                 int(b.num_computed_tokens_cpu[i])>=int(b.num_prompt_tokens[i]) for i in range(d)):
            return forward()
        ctx=self.context()
        from vllm_ascend.attention.attention_v1 import _EXTRA_CTX
        if (getattr(getattr(ctx,"cudagraph_runtime_mode",None),"name",None)!="NONE"
                or getattr(ctx,"capturing",False) or _EXTRA_CTX.capturing or _EXTRA_CTX.is_draft_model
                or not isinstance(getattr(ctx,"attn_metadata",None),dict)):
            return forward()
        live=dict(thread=get_ident(),current=None,rows=n,layers=[],checks=[],hits=[],info=[],plans={},
                  stream=self.t.npu.current_stream(),ctx=ctx)
        self.live=live
        try:
            result=forward()
        finally:
            self.live=None
            live["plans"].clear()
        if live["layers"]:
            self.finish(live)
        return result

    def core(self,i,obj,*args,**kw):
        live=self.live
        ctx=self.context()
        meta=ctx.attn_metadata.get(obj.prefix)
        if (meta is None or getattr(meta,"spec_sequence_masks",None) is None or
                meta.num_spec_decode_tokens==4*meta.num_spec_decodes):
            return self.native(obj,*args,**kw)
        need(ctx is live["ctx"] and live["thread"]==get_ident() and live["current"] is None
            and ctx.no_compile_layers.get(obj.prefix) is obj and meta.num_actual_tokens==live["rows"]
            and meta.num_spec_decodes>0 and self.t.npu.current_stream()==live["stream"]
            and not self.t.npu.is_current_stream_capturing(),"recurrent context")
        live["current"]=(i,meta,obj.kv_cache[1])
        try:return self.patched(obj,*args,**kw)
        finally:live["current"]=None

    def rgr(self,q,k,v,cache,**kw):
        if kw.get("num_accepted_tokens") is None:
            return self.op(q,k,v,cache,**kw)
        t=self.t
        s=self.live
        i,meta,ref=s["current"]
        need(cache is ref and cache.dtype==t.float32 and i not in s["layers"]
             and len(q)==meta.num_spec_decode_tokens and cache.ndim==4 and
             tuple(cache.shape[1:])==(12,128,128) and cache.stride(0)>=12*128*128
             and tuple(cache.stride()[1:])==(128*128,128,1),"ssm binding")
        s["layers"].append(i)
        meta_obj=meta.spec_decode_metadata
        idx=meta.spec_state_indices_tensor
        lengths=kw["actual_seq_lengths"]
        previous=kw["num_accepted_tokens"]
        write=kw["ssm_state_indices"]
        qsl=meta_obj.spec_causal_conv1d.query_start_loc
        need(lengths is meta_obj.actual_seq_lengths and len(idx)==meta.num_spec_decodes
             and idx.shape[1]==4 and write.numel()==len(q),"recurrent geometry")
        rest=meta.non_spec_state_indices_tensor
        live=[idx,lengths,qsl,previous,write]
        if rest is not None:live.append(rest if rest.ndim==1 else rest[:,0])
        key=(id(meta),len(cache))
        # No writes may occur on an unproved or changed physical plan.
        if key in s["plans"]:
            saved=s["plans"][key][-1]
            need(len(saved)==len(live) and all(lhs.shape==rhs.shape and lhs.dtype==rhs.dtype and
                 lhs.device==rhs.device for lhs,rhs in zip(live,saved)),"metadata changed")
            match=t.stack([(lhs==rhs).all() for lhs,rhs in zip(live,saved)]).all()
            need(bool(match.item()),"metadata changed before update")
        else:
            matrix=idx.tolist()
            a=previous.tolist()
            widths=lengths.tolist()
            starts=qsl.tolist()
            if len(widths)==len(idx)+1 and widths[0]==0:widths=widths[1:]
            need(len(widths)==len(a)==len(matrix) and sum(widths)==len(q)
                 and len(starts)==len(idx)+1 and starts[0]==0
                 and widths==[y-x for x,y in zip(starts,starts[1:])]
                 and all(1<=n<=4 for n in a+widths),"accepted depth")
            rest=meta.non_spec_state_indices_tensor
            other=[] if rest is None else (rest if rest.ndim==1 else rest[:,0]).tolist()
            packed=[j for row,width in zip(matrix,widths) for j in row[:width]]
            reads=[row[n-1] for row,n in zip(matrix,a)]
            def valid(ids):
                return len(ids)==len(set(ids)) and all(0<j<len(cache) and j not in other for j in ids)
            need(write.tolist()==packed and valid(packed) and valid(reads)
                 and all(j not in packed or j in row[:w] for j,row,w in zip(reads,matrix,widths)),
                 "unproved recurrent ownership")
            targets=[u for u,n in enumerate(a) if n>widths[u]]
            moved=t.tensor([1 if u in targets else n for u,n in enumerate(a)],dtype=previous.dtype,device=previous.device)
            s["plans"][key]=(matrix,widths,a,packed,other,targets,moved,tuple(x.clone() for x in live))
        matrix,widths,a,packed,other,targets,moved,saved=s["plans"][key]
        s["info"].append([widths,a,targets])
        verify=self.info[1]["mode"]=="verify"
        if verify:
            s["checks"].append((previous==saved[3]).all() & (write==saved[4]).all())
        if not targets:
            return self.op(q,k,v,cache,**kw)
        s["hits"].append(i)
        if verify:
            gold,post=oracle414(t,self.op,q,k,v,cache,g=kw["g"],beta=kw["beta"],scale=kw["scale"],
                             M=matrix,a=a,lens=widths,other=other,flat=packed)
        # Rebase only the SSM read. Convolution has already consumed its own
        # unmodified previous depth. Slot zero is an owned output of this step.
        for u in targets:
            row=matrix[u]
            cache[row[0]].copy_(cache[row[a[u]-1]])
        out=self.op(q,k,v,cache,**dict(kw,num_accepted_tokens=moved))
        if verify:
            observed=t.stack([cache[j] for j in packed])
            need(out.dtype==gold.dtype==t.bfloat16 and observed.dtype==post.dtype==t.float32
                and out.shape==gold.shape and observed.shape==post.shape,"oracle shape")
            s["checks"].append(((out.view(t.int16)==gold.view(t.int16)) & t.isfinite(out)).all())
            s["checks"].append(((observed.view(t.int32)==post.view(t.int32)) & t.isfinite(observed)).all())
        return out

    def finish(self,s):
        folder,identity=self.info
        self.step+=1
        if self.log is None:
            folder.mkdir(mode=0o700,exist_ok=True)
            need(not folder.is_symlink() and not folder.stat().st_mode&0o077,"proof directory")
            self.log=(folder/("rank-%d.jsonl"%identity["rank"])).open("x",buffering=1)
        flags=self.t.stack(s["checks"]).tolist() if s["checks"] else []
        bad=[i for i,v in enumerate(flags) if not v]
        record=dict(identity,step=self.step,n=s["rows"],calls=s["layers"],hits=s["hits"],
                  info=s["info"][0],checked=len(flags),failed=bad)
        print(json.dumps(record,separators=(",",":")),file=self.log)
        need(not bad and s["layers"]==list(LAYERS) and all(v==s["info"][0] for v in s["info"])
             and (not s["hits"] or s["hits"]==list(LAYERS))
             and len(flags)==(len(LAYERS)+2*len(s["hits"]) if identity["mode"]=="verify" else 0),
             "GDN state correction or reference")



class _Route32(_Route415):
    """Reuse the nonuniform speculative packing map only inside one physical metadata group."""
    def __init__(self,t,native,context,info):
        from types import FunctionType
        super().__init__(t,native,context,info)
        name="_flatten_recurrent_state_indices"
        helper=native.__globals__[name]
        need(isinstance(helper,FunctionType) and helper.__globals__ is native.__globals__
             and name in native.__code__.co_names and helper.__code__.co_varnames[:3]==
             ("state_indices","total_tokens","query_start_loc"),"unexpected index helper")
        self.flatten=helper
        self.patched=FunctionType(native.__code__,dict(self.patched.__globals__, **{name:self.pack}),
                         native.__name__,native.__defaults__,native.__closure__)
        self.patched.__kwdefaults__=native.__kwdefaults__
    def pack(self,state_indices,total_tokens,query_start_loc):
        s=self.live
        def fresh():return self.flatten(state_indices,total_tokens,query_start_loc)
        if s is None or s["current"] is None or state_indices.ndim!=2 or query_start_loc is None:
            return fresh()
        i,m,c=s["current"]
        def alias(x,y):
            return (x.shape==y.shape and x.dtype==y.dtype and x.device==y.device
                    and x.data_ptr()==y.data_ptr() and x.stride()==y.stride())
        if (total_tokens!=m.num_spec_decode_tokens or total_tokens>=state_indices.numel()
                or not alias(state_indices,m.spec_state_indices_tensor)
                or not alias(query_start_loc,m.spec_decode_metadata.spec_causal_conv1d.query_start_loc)
                or self.t.npu.current_stream()!=s["stream"] or get_ident()!=s["thread"]):
            return fresh()
        key=(id(m),len(c))
        # The first call uses the actual installed helper. rgr validates its output
        # and freezes all source columns and associated state before any write.
        # Subsequent rgr calls compare their live columns with those snapshots
        # (including the current qsl and matrix) before launching the recurrence.
        if key not in s["plans"]:return fresh()
        saved=s["plans"][key][-1]
        if not (alias(state_indices,m.spec_state_indices_tensor) and saved[4].is_contiguous()):
            return fresh()
        out=saved[4].clone()
        if self.info[1]["mode"]=="verify":
            original=fresh()
            need(original.shape==out.shape and original.dtype==out.dtype and
                 original.device==out.device and self.t.equal(out,original),"different packed indices")
        s.setdefault("reuse",[]).append(i)
        return out
    def finish(self,s):
        used=s.get("reuse",[])
        need(set(used)<=set(s["layers"]) and len(set(used))==len(used),"packed indices coverage")
        self.info[1]["reuse"]=used
        super().finish(s)

def bind(t, runner, table, donor, receiver, builder, get_context, patched, emit, verify,
         host_builder=None, *, guarded, depth=1,info415=None):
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

    route=None
    if depth==3 and info415 is not None:
        route=(_Route415 if guarded else _Route32)(t,native,get_context,info415)
        need(not hasattr(runner,"_route415"),"overlap")
        runner._route415=route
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
        if frame is None and route is not None and route.live is not None:
            i=by_name.get(self.prefix)
            if i is not None and layers[i] is self:
                return route.core(i,self,*args,**kwargs)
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
         gdn_attn_builder.AscendGDNHostMetadataBuilder, guarded=guarded, depth=depth,
         info415=(root.parent/"route415",dict(rank=rank,logical=logical,physical=actual,
                   mode=mode,pid=os.getpid(),source=digest(__file__))))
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
