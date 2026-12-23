"""S81 four-piece mixed projection geometry. CPU-only tree and row audit.

python3 -B quad81.py                         # all 449 heights
python3 -B quad81.py --rows 7184             # one reviewed plan
python3 -B quad81.py --check audit.json      # independently recompute

The K64 placement model comes from tri_tree22. It cannot certify actual
HCCL implementation choices, GEMM precision, cache state or performance.
Only projection/ALT buffers may be packed. Before BA or either attention
path, restore norm2 and Q(KV/Z) to the original logical order.
"""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import cross26
import tri21_flow
import tri_tree22
import tw_stream


PINS = {
    "tw_stream.py": "883b933b7f85e8cef6cc87a3ca3eace4938a0da3954631e5571cb72e93aac60a",
    "tri21_flow.py": "11fc3729fd2e4e7ee607632e1d7d633fb6fea10634d88a39af5c73cd5264c310",
    "tri_tree22.py": "49e20db8f3043b6a8672dddc0e346bbcbccad7c4bccf994376e24f4495668aa2",
    "cross26.py": "99a524a6c7cf01f137bb2ba617be533c22659b000c6024139a22df4fceb185c1",
}
HEIGHTS = range(7168, 8065, 2)
K = 1920
ZONES = 12
FLAGS = dict(conditional_on_k64=True, physical_collective_verified=False,
             device_measurement=False, numerical_gate_passed=False,
             performance=False, formal=False, model_claim=False)


def need(ok, reason):
    if not ok:
        raise ValueError("S81 "+reason)


def identity(value):
    return sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                             allow_nan=False).encode()).hexdigest()


def source(path):
    path = Path(path)
    need(path.is_file() and not path.is_symlink(), "source identity")
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def reference():
    for mod in (tw_stream, tri21_flow, tri_tree22, cross26):
        name = mod.__name__+".py"
        need(Path(mod.__file__).name == name and source(mod.__file__) == PINS[name],
             "parent drift "+name)
    need(tri_tree22.tw_stream is tw_stream and tri_tree22.tri21_flow is tri21_flow
         and sha256(tri21_flow.LAYOUT.encode()).hexdigest() == cross26.TRI_LAYOUT,
         "three-piece binding")
    scope = dict(reference=tw_stream)
    exec(compile(tri21_flow.LAYOUT, "<S21 original layout>", "exec"), scope)
    exec(compile(cross26.BOUND, "<S26 original merge>", "exec"), scope)
    return scope["permutations"], scope["_cross_runs"]


def width(n):
    need(type(n) is int and n in HEIGHTS, "unsupported mixed row count")
    return K


def pieces(n, k=None):
    value = width(n)
    need(k is None or type(k) is int and k == value, "unsupported four-piece offset")
    return (value, value, value, n-3*value)


def permutations(n, k=None):
    """Gather order and inverse in the same convention as tri21_flow."""
    k = pieces(n, k)[0]
    packed, _ = tw_stream.permutations(n, 3*k)
    m = k//ZONES
    rows = [r for offset in (0, m, 2*m) for start in range(0, 3*k, 3*m)
            for r in packed[start+offset:start+offset+m]]
    rows.extend(packed[3*k:])
    need(sorted(rows) == list(range(n)), "nonbijective gather")
    inverse = [0]*n
    for i, row in enumerate(rows):
        inverse[row] = i
    return rows, inverse


def indices(t, device, n, k=None):
    return tuple(t.tensor(v, dtype=t.long, device=device) for v in permutations(n, k))


def runs(n, k=None):
    """48 (piece, local start, length) rows for a single ordered cat."""
    sizes = pieces(n, k)
    prefix = sizes[0]//ZONES
    spans, tail = [], 0
    for j in range(ZONES):
        a = (n*j+ZONES-1)//ZONES
        b = (n*(j+1)+ZONES-1)//ZONES
        remaining = b-a-3*prefix
        need(remaining > 0, "missing zone tail")
        spans.extend((i, j*prefix, prefix) for i in range(3))
        spans.append((3, tail, remaining))
        tail += remaining
    need(tail == sizes[3], "tail coverage")
    return tuple(spans)


def restore(t, parts, n, k=None):
    """Materialize a full original-order tensor, including crossing rows."""
    sizes = pieces(n, k)
    need(len(parts) == 4 and all(len(x) == size for x, size in zip(parts, sizes)),
         "piece size")
    return t.cat([parts[i].narrow(0, start, size) for i, start, size in runs(n, k)], dim=0)


def inverse_runs(sizes, spans):
    """Independent expansion of logical views. Never use gather as an inverse."""
    offset = [sum(sizes[:i]) for i in range(len(sizes))]
    used = [0]*len(sizes)
    inverse = []
    need(len(spans) == len(sizes)*ZONES, "run count")
    for pos, (piece, start, count) in enumerate(spans):
        need(all(type(v) is int for v in (piece, start, count))
             and piece == pos % len(sizes) and start == used[piece]
             and count > 0 and start+count <= sizes[piece], "invalid run")
        first = offset[piece]+start
        inverse.extend(range(first, first+count))
        used[piece] += count
    need(used == list(sizes), "incomplete run inventory")
    return inverse


def describe(n, k=None):
    """Return a mix27-style route and inverse for the new variant only."""
    sizes = pieces(n, k)
    spans = runs(n, k)
    return dict(pieces=list(sizes), logical=[list(s) for s in spans]), inverse_runs(sizes, spans)


def verify(n, sizes, order, inverse, spans):
    need(type(n) is int and n in HEIGHTS and len(sizes) in (3, 4)
         and all(type(i) is int and i > 0 for i in sizes) and sum(sizes) == n,
         "invalid dimensions")
    need(len(order) == len(inverse) == n and
         all(type(i) is int and 0 <= i < n for i in order) and
         all(type(i) is int and 0 <= i < n for i in inverse) and
         inverse_runs(sizes, spans) == inverse and
         all(order[idx] == i for i, idx in enumerate(inverse)), "original row recovery")
    full = tri_tree22.boundaries(n)
    signatures = [None]*n
    crossings = 0
    offset = 0
    for piece, count in enumerate(sizes):
        cut = tri_tree22.boundaries(count)
        for i in range(count):
            logical = order[offset+i]
            native = tri_tree22.signature(logical, full)
            observed = tri_tree22.signature(i, cut)
            need(native == observed, "native K64 signature")
            if native[1] != 5120:
                need(piece == len(sizes)-1, "crossing outside tail")
                crossings += 1
            signatures[logical] = observed
        offset += count
    return signatures, crossings


def _certify(n, ref):
    width(n)
    tri_order, tri_runs = ref
    old = tri21_flow.width(n)
    a, b = tri_order(n, old)
    prior = (old, old, n-2*old)
    old_signatures, old_cross = verify(n, prior, a, b, tri_runs(n, old))
    route, recovered = describe(n)
    rows, inv = permutations(n)
    need(inv == recovered, "gather and restoration disagree")
    signatures, crossing = verify(n, route["pieces"], rows, inv, route["logical"])
    need(signatures == old_signatures and crossing == old_cross, "three-piece placement")
    return dict(route, rows_examined=n, k=K, three_pieces=list(prior),
                order_sha256=identity([rows, inv]), three_order_sha256=identity([a, b]),
                logical_sha256=identity(route["logical"]), crossing_rows=crossing,
                mismatches=0, native_mismatches=0, three_piece_mismatches=0,
                restored_rows=n, sum_calls=8, tail_below_1536=n-3*K < 1536,
                ba_input_order="original", **FLAGS)


def certify(n):
    """Verify one height and return the route with its parent and order pins."""
    return _certify(n, reference())


def audit():
    ref = reference()
    rows = [_certify(n, ref) for n in HEIGHTS]
    total = sum(v["rows_examined"] for v in rows)
    crossing = sum(v["crossing_rows"] for v in rows)
    small = [v["rows_examined"] for v in rows if v["tail_below_1536"]]
    tails = [v["pieces"][-1] for v in rows]
    need(len(rows) == 449 and total == 3419584 and crossing == 3140 and
         small == list(range(7168, 7296, 2)), "complete width coverage")
    return dict(schema=81, source=source(__file__), pins=dict(PINS),
                widths=len(rows), minimum_height=HEIGHTS.start, maximum_height=HEIGHTS[-1],
                stride=HEIGHTS.step, rows=total, restored_rows=sum(v["restored_rows"] for v in rows),
                crossing_rows=crossing, mismatched_widths=[], native_mismatches=0,
                three_piece_mismatches=0, first_three=[K]*3, tail_range=[min(tails), max(tails)],
                tail_below_1536_heights=small, logical_runs=48,
                all_plans_sha256=identity(rows), ba_input_order="original",
                limitations=["Original K64 zone and within-row cut only. The physical reduction tree is unobserved.",
                             "A height below the prior mix27 piece floor needs its own device review.",
                             "Eight SUM operations per projection chain. No mutation of three-piece service code."],
                **FLAGS)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--check", type=Path)
    args = parser.parse_args()
    result = audit() if args.rows is None else certify(args.rows)
    if args.check is not None:
        need(args.check.is_file() and not args.check.is_symlink(), "check target")
        need(identity(json.loads(args.check.read_bytes())) == identity(result), "report drift")
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), allow_nan=False))


if __name__ == "__main__":
    main()
