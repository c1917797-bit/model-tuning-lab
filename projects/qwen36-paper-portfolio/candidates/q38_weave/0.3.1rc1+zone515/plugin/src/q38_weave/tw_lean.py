"""TokenWeave projection chain with explicit per-piece storage handoffs.

Inference only. The caller supplies the same validated row bijection and two
streams as tw_stream. Trace and intact controls keep their historical code.
"""
from contextlib import nullcontext
import os

from . import tw_stream as reference

FIELDS = reference.FIELDS
def permutations(n,k):
    if not 0 < 2*k < n or k % 12:
        raise ValueError("invalid three-piece geometry")
    # Use the known-safe 2*k run in each original zone, splitting each
    # run in half. Preserve crossing rows and their order in piece three.
    combined,_ = reference.permutations(n,2*k)
    m = k//12
    rows = [r for offset in (0,m) for start in range(0,2*k,2*m)
            for r in combined[start+offset:start+offset+m]]
    rows.extend(combined[2*k:])
    if sorted(rows) != list(range(n)):
        raise ValueError("nonbijective three-piece map")
    inverse = [0]*n
    for i,r in enumerate(rows):
        inverse[r] = i
    return rows,inverse


from weakref import ref as _cross_ref

_cross_orders = {}
_cross_tri = permutations
_cross_parent = reference.permutations


def _cross_runs(n,k):
    m = k//12
    spans = []
    tail = 0
    for j in range(12):
        # The crossing row belongs to the uneven piece.
        count = (n*(j+1)+11)//12 - (n*j+11)//12 - 2*m
        if count <= 0:
            raise ValueError("invalid inverse run")
        spans.extend(((0,j*m,m),(1,j*m,m),(2,tail,count)))
        tail += count
    if tail != n-2*k:
        raise ValueError("incomplete inverse")
    return tuple(spans)


def indices(t,device,n,k):
    if permutations is not _cross_tri or reference.permutations is not _cross_parent:
        raise ValueError("three-piece selector changed")
    result = tuple(t.tensor(v,dtype=t.long,device=device) for v in permutations(n,k))
    if 7168 <= n <= 8064 and not n%2 and k == ((n+576)//1152)*384:
        _cross_orders[n,k] = (_cross_ref(result[0]),_cross_ref(result[1]),_cross_runs(n,k))
    return result


def _cross_merge(t,parts,spans):
    return t.cat([parts[i].narrow(0,start,size) for i,start,size in spans],dim=0)


if "Q38_TW_RESTORE" in os.environ:
    raise ValueError("unapproved restore environment override")
RESTORE = "select"
if RESTORE not in ("copy", "select"):
    raise ValueError("Q38_TW_RESTORE must be copy or select")


class ResidualPieces:
    """One-use ALT payload. All data reads in measure stay on its owner stream."""
    __slots__ = ("chunks","stream","order","cut")

    def __init__(self,chunks,stream,order,cut):
        if stream is None or type(chunks) is not tuple or len(chunks) != 3:
            raise ValueError("invalid residual owner")
        n = len(order[0])
        if (tuple(len(x) for x in chunks) != (cut,cut,n-2*cut) or
                not all(x.is_contiguous() for x in chunks)):
            raise ValueError("invalid residual geometry")
        self.chunks,self.stream,self.order,self.cut = chunks,stream,order,cut


def logical_residual(t,edge,stream,order,k):
    """Verification only. Fence the extra main-stream read even on failure."""
    if (type(edge) is not ResidualPieces or edge.stream is not stream or
            edge.order is not order or edge.cut != k):
        raise ValueError("wrong residual verification context")
    # compute acquired every AddNorm2 before returning. Hold edge across
    # the fence, so the allocator cannot recycle chunks before cat reads.
    try:
        packed = t.cat(edge.chunks)
    finally:
        used = t.npu.Event()
        used.record()
        with t.npu.stream(stream):
            stream.wait_event(used)
    return t.index_select(packed,0,order[1])


def compute(t, d, ar, norm, order=None, k=None, stream=None, trace=False, profile=None):
    packed_in = d.get("packed_in", False)
    packed_out = d.get("packed_out", False)
    if type(packed_in) is not bool or type(packed_out) is not bool:
        raise ValueError("ALT flags must be bool")
    if (packed_in or packed_out) and (order is None or trace or RESTORE != "select"):
        raise ValueError("packed ALT needs a non-trace select split")
    if (packed_in or packed_out) and stream is None:
        raise ValueError("residual edges require one communication stream")
    if packed_in:
        edge = d["res"]
        if (type(edge) is not ResidualPieces or edge.stream is not stream or
                edge.order is not order or edge.cut != k):
            raise ValueError("wrong ALT residual consumer")
    if trace and order is not None:
        raise ValueError("reference tracing supports two pieces only")
    if order is None:
        return reference.compute(t, d, ar, norm, order, k, stream, trace, profile)
    idx, inv = order
    n = len(idx)
    bound = _cross_orders.get((n,k))
    spans = (bound[2] if bound is not None and bound[0]() is idx and bound[1]() is inv
             else None)
    if len(inv) != n or len(d["x"]) != n or (not packed_in and len(d["res"]) != n) or not 0 < 2*k < n or k % 12:
        raise ValueError("invalid row map")
    selectors = (idx[:k], idx[k:2*k], idx[2*k:])
    main = t.npu.current_stream() if stream is not None else None
    linear = t.nn.functional.linear
    # Keep both the event and the storage it protects alive up to the
    # corresponding wait on its allocation stream. No CPU synchronization.
    events = []
    pending = [{}, {}, {}]

    def record():
        event = t.npu.Event()
        event.record()
        events.append(event)
        return event

    def mark(name):
        if profile is not None:
            e = t.npu.Event(enable_timing=True)
            e.record()
            profile[name] = e

    def enqueue(i, stage, a, residual):
        h = pending[i]
        # a and the first residual are owned by main. Do not release them
        # until main has enqueued a wait on this piece's completion.
        h["producer"] = (a, residual)
        if stream is not None:
            ready = record()
        with t.npu.stream(stream) if stream is not None else nullcontext():
            if stream is not None:
                stream.wait_event(ready)
            if stage == "2":
                # MLP consumed the first AddNorm on main before ready.
                # Residual one is still protected by the argument above.
                del h["value"], h["residual"]
            mark(f"ar{stage}.{i}.start")
            y = ar(a)
            h["value"], h["residual"] = norm(y, residual, d["w" + stage])
            mark(f"ar{stage}.{i}.end")
            if stream is not None:
                h["done"] = record()

    def acquire(i):
        h = pending[i]
        if stream is not None:
            main.wait_event(h.pop("done"))
        del h["producer"]
        return h

    def release_on_origin():
        if stream is not None:
            # The last collective was already submitted. This fence
            # protects reuse of AddNorm2 storage on its origin stream
            # without stalling either communication stage.
            used = record()
            with t.npu.stream(stream):
                stream.wait_event(used)

    def restore(key, piece, select):
        if key not in out:
            out[key] = piece.new_empty((n, piece.shape[1]))
        # The two selectors are disjoint, exhaustive, and order-preserving
        # within each piece. Only write the current piece's rows.
        out[key].index_copy_(0, select, piece)

    out = {}
    try:
        for i, select in enumerate(selectors):
            x = t.index_select(d["x"], 0, select)
            if packed_in:
                r = edge.chunks[i]
            else:
                r = t.index_select(d["res"], 0, select)
            mark(f"o.{i}.start")
            a = linear(x, d["wo"])
            mark(f"o.{i}.end")
            del x
            enqueue(i, "1", a, r)
            del a, r
        for i in range(3):
            h = acquire(i)
            mark(f"mlp.{i}.start")
            up = linear(h["value"], d["wup"])
            activation = t.ops.npu.npu_swiglu(up)
            del up
            a = linear(activation, d["wd"])
            del activation
            mark(f"mlp.{i}.end")
            enqueue(i, "2", a, h["residual"])
            del a
        for i, select in enumerate(selectors):
            h = acquire(i)
            mark(f"q.{i}.start")
            q = linear(h["value"], d["wq"])
            mark(f"q.{i}.end")
            h["q"] = q
            del q
        # Allocate the returned tensors only after both projection pieces
        # have consumed their inputs. Release one complete field at a time.
        for key, name in (("norm2", "value"), ("q", "q"), ("res2", "residual")):
            if spans is not None and key in ("q","norm2"):
                pieces = tuple(piece[name] for piece in pending)
                if d.get("equal_zones",False):
                    # Every piece stores the same run in each of 12 zones.
                    # Concatenating columns forms consecutive logical rows.
                    # No row, residual or BA consumer is reordered.
                    if n%12 or any(p.ndim!=2 or len(p)%12 or not p.is_contiguous() for p in pieces):
                        raise ValueError("unexpected grouped output")
                    out[key] = t.cat([p.view(12,-1) for p in pieces],dim=1).view(n,pieces[0].shape[1])
                    d["zone_merges"] = d.get("zone_merges",0)+1
                else:
                    out[key] = _cross_merge(t,pieces,spans)
                if key != "q":
                    release_on_origin()
                del pieces
                for piece in pending:
                    del piece[name]
                continue
            if packed_out and key == "res2":
                # All three buffers were allocated by AddNorm2 on stream.
                # The next AddNorm1 reads those exact buffers on that same
                # stream. No main read, transfer, copy or record_stream.
                out[key] = ResidualPieces(tuple(piece[name] for piece in pending),
                                          stream,order,k)
                continue
            if RESTORE == "select":
                packed = t.cat([piece[name] for piece in pending])
            else:
                for piece, select in zip(pending, selectors):
                    restore(key, piece[name], select)
            if key != "q":
                release_on_origin()
            for piece in pending:
                del piece[name]
            if RESTORE == "select":
                out[key] = t.index_select(packed, 0, inv)
                del packed
    except Exception:
        if stream is not None:
            # Release partially consumed buffers in stream order, even on a
            # rejected operator. Never replay a collective from this path.
            with t.npu.stream(stream):
                comm_tail = record()
            main.wait_event(comm_tail)
            main_tail = record()
            with t.npu.stream(stream):
                stream.wait_event(main_tail)
        raise
    return {"res2": out["res2"], "norm2": out["norm2"], "q": out["q"]}
