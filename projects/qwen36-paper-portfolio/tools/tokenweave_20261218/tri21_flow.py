"""Three per-zone runs, preserving the audited ALT operators and reductions."""
from hashlib import sha256

INPUT_SHA = "730ca8814778d49559b49aa0f9d44a2c937a8df12f43168debf6e693a6a81fbb"


def width(n):
    # Precommitted nearest third, 384 = lcm(12,128,192). The lower
    # granularity only serves the small CPU tests, never a service frame.
    unit = 384 if n >= 1152 else 12
    k = (n + 3*unit//2)//(3*unit)*unit
    if not 0 < 2*k < n:
        raise ValueError("too few rows for three pieces")
    return k


LAYOUT = '''def permutations(n,k):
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


def indices(t,device,n,k):
    return tuple(t.tensor(v,dtype=t.long,device=device) for v in permutations(n,k))


'''


def render(source: bytes) -> bytes:
    if type(source) is not bytes or sha256(source).hexdigest() != INPUT_SHA:
        raise ValueError("unapproved ALT deployment")
    text = source.decode("utf-8")
    for old,new in (
            ("permutations = reference.permutations\ncuts = reference.cuts\nindices = reference.indices\n",
             LAYOUT),
            ("    if order is None or trace:\n",
             '    if trace and order is not None:\n'
             '        raise ValueError("reference tracing supports two pieces only")\n'
             '    if order is None:\n'),
            ("or not 0 < k < n:", "or not 0 < 2*k < n or k % 12:"),
            ("selectors = (idx[:k], idx[k:])", "selectors = (idx[:k], idx[k:2*k], idx[2*k:])"),
            ("pending = [{}, {}]", "pending = [{}, {}, {}]"),
            ("0 if i == 0 else k, len(select)", "i*k, len(select)"),
            ("for i in range(2):", "for i in range(3):")):
        if text.count(old) != 1:
            raise ValueError("ambiguous three-piece anchor " + old)
        text = text.replace(old, new)
    result = text.encode("utf-8")
    compile(result,"<tw_lean.tri21>","exec")
    return result
