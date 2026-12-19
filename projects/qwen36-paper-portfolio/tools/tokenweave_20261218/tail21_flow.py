"""Overlap ALT output assembly with the two unchanged next projections."""
from hashlib import sha256

INPUT_SHA = "730ca8814778d49559b49aa0f9d44a2c937a8df12f43168debf6e693a6a81fbb"

ALLOCATE = '''            if i == 1:
                # Allocate on main before the final existing ready event.
                # This orders any allocator reuse ahead of the comm writes.
                shape = (n, d["res"].shape[1])
                out["norm2"] = d["res"].new_empty(shape)
                out["res2"] = d["res"].new_empty(shape)
'''

TAIL = '''        # acquire(0) releases its main allocations and waits only for
        # AddNorm2(0). No main dependency on AddNorm2(1) until Q1.
        acquire(0)
        with t.npu.stream(stream) if stream is not None else nullcontext():
            mark("tail.start")
            # The residual slices have no reader on main. Retire them on
            # their allocation stream before creating the norm2 temporary.
            if packed_out:
                t.cat([p["residual"] for p in pending], out=out["res2"])
            else:
                packed = t.cat([p["residual"] for p in pending])
                t.index_select(packed, 0, inv, out=out["res2"])
                del packed
            for piece in pending:
                del piece["residual"]
            packed = t.cat([p["value"] for p in pending])
            t.index_select(packed, 0, inv, out=out["norm2"])
            del packed
            mark("tail.end")
            if stream is not None:
                restored = record()

        for i in range(2):
            h = pending[0] if i == 0 else acquire(1)
            mark(f"q.{i}.start")
            h["q"] = linear(h["value"], d["wq"])
            mark(f"q.{i}.end")
        # Values originated on comm. Delay their release until comm has
        # enqueued the main consumption fence, after the final Q read.
        release_on_origin()
        for piece in pending:
            del piece["value"]
        packed = t.cat([p["q"] for p in pending])
        for piece in pending:
            del piece["q"]
        out["q"] = t.index_select(packed, 0, inv)
        del packed
        if stream is not None:
            # Join after restoring Q. All returns belong to main, including
            # the two out= destinations and the packed cross-layer residual.
            main.wait_event(restored)
    except BaseException:
'''


def render(source: bytes) -> bytes:
    if type(source) is not bytes or sha256(source).hexdigest() != INPUT_SHA:
        raise ValueError("unapproved ALT deployment")
    text = source.decode("utf-8")
    # The pinned ALT source hard-locks RESTORE to select, including on the
    # last (unpacked) residual. There is no copy path to switch at runtime.
    def span(first, after, replacement):
        nonlocal text
        if text.count(first) != 1 or text.count(after) != 1:
            raise ValueError("ambiguous tail anchor")
        start = text.index(first)
        stop = text.index(after, start)
        text = text[:start] + replacement + text[stop:]
    span("    def restore(key, piece, select):", "    out = {}", "")
    anchor = '            enqueue(i, "2", a, h["residual"])'
    if text.count(anchor) != 1:
        raise ValueError("missing final producer")
    text = text.replace(anchor, ALLOCATE + anchor)
    span("        for i, select in enumerate(selectors):\n            h = acquire(i)",
         "        if stream is not None:\n            # Release partially", TAIL)
    result = text.encode("utf-8")
    compile(result, "<tw_lean.tail21>", "exec")
    return result
