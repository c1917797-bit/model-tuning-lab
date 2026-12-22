"""S63, offline TP4 projection + logical BA only, no service entry point.

programs(layout) follows joint41's (flows, parent pins, route) convention.
The C routing pin stays join25.C for the chain loader. Bind sources(layout)
as well: those two digests cover the complete measured C and Z bodies.
Pass the rank-local [24,5120] B/A weight as state["wba"] on GDN frames
only. The harness must bind this to the real next layer and verify against
an independent linear on the captured full logical norm2. Both arms return
res2, norm2, q and, for GDN, ba. Never feed these results to a live model.
"""
from hashlib import sha256
from pathlib import Path
from types import ModuleType

import mix27 as m

MODE = "bridge63"
PARENT = "6e22c78dda216fbea4f40a43d12e38dc20f7f26681d119b04cda9680776b1b7a"
ANCHOR = '            if packed_out and key == "res2":'
Q_START = '''        for i, select in enumerate(selectors):
            h = acquire(i)
            mark(f"q.{i}.start")
'''
OLD_RETURN = '''    return {"res2": out["res2"], "norm2": out["norm2"], "q": out["q"]}
'''
RETURN = '''    result = {"res2": out["res2"], "norm2": out["norm2"], "q": out["q"]}
    if wba is not None:
        result["ba"] = out["ba"]
    return result
'''
GUARD = '''    if (trace or order is None or stream is None or stream == t.npu.current_stream()
            or d.get("packed_in") is not True or d.get("packed_out") is not True
            or len(d["x"]) != route["rows"] or k != route["k"]):
        raise ValueError("S63 requires the bound two-stream three-piece ALT chain")
    wba = d.get("wba")
    if wba is not None and (tuple(wba.shape) != (24, d["wq"].shape[1])
            or wba.dtype != t.bfloat16 or wba.device != d["x"].device):
        raise ValueError("invalid rank-local BA weight")
'''
CONTROL = '''        if wba is not None:
            out["ba"] = linear(out["norm2"], wba)
'''

# The three AR2/Norm2 producers, on the same side stream, have already
# recorded their individual ready events. Never move a Q wait past the
# corresponding ready dependency or make it wait for the full assembly.
START = '''        with t.npu.stream(stream):
            pieces = tuple(piece["value"] for piece in pending)
            out["norm2"] = scatter(t, pieces, route["logical"])
            del pieces
            if wba is not None:
                out["ba"] = linear(out["norm2"], wba)
            assembled = record()
'''

# All Q reads have been submitted. Fence them on the allocation stream
# before dropping the three source buffers. Preserve C's single Q merge.
SKIP = '''            if key == "norm2":
                release_on_origin()
                for piece in pending:
                    del piece[name]
                continue
'''

# The late join is after Q assembly. Ordered consumption alone does not
# cover future uses of the returned allocations on main. Use the same
# allocator handoff as tw_stream. CPU fixtures have no device allocator.
JOIN = '''        main.wait_event(assembled)
        if out["norm2"].device.type != "cpu":
            out["norm2"].record_stream(main)
            if wba is not None:
                out["ba"].record_stream(main)
'''


def _render(control, side):
    m.check(sha256(control.encode()).hexdigest() == PARENT, "not the sealed join25.C")
    edits = [('    packed_in = d.get("packed_in", False)\n', GUARD),
             ('    except Exception:\n', JOIN if side else CONTROL)]
    if side:
        edits.extend([(Q_START, START), (m.MERGE, SKIP)])
    text = control
    for anchor, before in edits:
        text = m.edit(text, anchor, before+anchor)
    text = m.edit(text, OLD_RETURN, RETURN)
    reverse = m.edit(text, RETURN, OLD_RETURN)
    for anchor, before in reversed(edits):
        reverse = m.edit(reverse, before+anchor, anchor)
    m.check(reverse == control, "nonlocal change to projection chain")
    return text


def _bodies(layout, mode):
    m.check(mode == MODE, "unrecognized S63 schedule")
    flows, pins, route = m.j.programs(layout)
    path = Path(flows["A"].__file__)
    raw = path.read_bytes()
    m.check(not path.is_symlink() and sha256(raw).hexdigest() == m.xy.LEAN and
            pins["C"] == PARENT, "S63 parent drift")
    control = m.edit(raw.decode(), ANCHOR, m.MERGE+ANCHOR)
    n, k = route["rows"], route["k"]
    m.check(7168 <= n <= 8064 and n % 2 == 0 and k == ((n+576)//1152)*384 and
            layout["pieces"] == [k, k, n-2*k], "unbound piece geometry")
    order, inv = flows["C"].permutations(n, k)
    # Check all 36 narrow() runs against the original inverse, including
    # every fractional zone crossing in the uneven third piece.
    spans = route["logical"]
    offsets = (0, k, 2*k)
    m.check(len(spans) == 36 and all(0 <= i < 3 and size > 0 and
            0 <= start <= layout["pieces"][i]-size for i, start, size in spans)
            and [offsets[i]+start+j for i,start,size in spans for j in range(size)] == inv
            and [order[r] for r in inv] == list(range(n))
            and m.identity([order, inv]) == route["selector_sha"] == layout["order_sha256"],
            "unverified BA input order")
    bodies = {arm: _render(control, arm == "Z") for arm in ("C", "Z")}
    actual = {arm: sha256(body.encode()).hexdigest() for arm, body in bodies.items()}
    m.check(len({PARENT, *actual.values()}) == 3, "indistinct S63 programs")
    return bodies, actual, route


def sources(layout, mode=MODE):
    """Actual source digests, including the control's additional BA call."""
    return _bodies(layout, mode)[1]


def programs(layout, mode=MODE):
    bodies, actual, route = _bodies(layout, mode)
    flows = {}
    for arm, body in bodies.items():
        flow = ModuleType("bridge63_"+arm)
        vars(flow).update(route=route, scatter=m.screen.scatter)
        exec(compile(body, "<bridge63."+arm+">", "exec"), vars(flow))
        m.check(flow.reference is m.xy.base.control and flow.RESTORE == "select",
                "wrong projection implementation")
        flow.source_sha256 = actual[arm]
        flows[arm] = flow
    return flows, dict(C=PARENT, Z=actual["Z"]), route
