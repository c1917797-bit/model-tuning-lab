"""TokenWeave projection chain with explicit per-piece storage handoffs.

Inference only. The caller supplies the same validated row bijection and two
streams as tw_stream. Trace and intact controls keep their historical code.
"""
from contextlib import nullcontext
import os

import tw_stream as reference

FIELDS = reference.FIELDS
permutations = reference.permutations
cuts = reference.cuts
indices = reference.indices
RESTORE = os.getenv("Q38_TW_RESTORE", "copy")
if RESTORE not in ("copy", "select"):
    raise ValueError("Q38_TW_RESTORE must be copy or select")


def compute(t, d, ar, norm, order=None, k=None, stream=None, trace=False, profile=None):
    if order is None or trace:
        return reference.compute(t, d, ar, norm, order, k, stream, trace, profile)
    idx, inv = order
    n = len(idx)
    if len(inv) != n or len(d["x"]) != n or len(d["res"]) != n or not 0 < k < n:
        raise ValueError("invalid row map")
    selectors = (idx[:k], idx[k:])
    main = t.npu.current_stream() if stream is not None else None
    linear = t.nn.functional.linear
    # Keep both the event and the storage it protects alive up to the
    # corresponding wait on its allocation stream. No CPU synchronization.
    events = []
    pending = [{}, {}]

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
            r = t.index_select(d["res"], 0, select)
            mark(f"o.{i}.start")
            a = linear(x, d["wo"])
            mark(f"o.{i}.end")
            del x
            enqueue(i, "1", a, r)
            del a, r
        for i in range(2):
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
        for key, name in (("res2", "residual"), ("norm2", "value"), ("q", "q")):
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
    return out
