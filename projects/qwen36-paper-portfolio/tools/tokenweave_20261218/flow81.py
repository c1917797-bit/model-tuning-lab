"""S81 four-piece variant of the sealed S38 projection-chain control.

For the private TP4 frame runner only. Weight selection, residency, device
index verification, 11-field preflight, and paired clocks belong to the
outer S38 harness. Bind this file, quad81.py and the per-frame route in
that harness in addition to the geometry-independent compiled source pin.
"""
from hashlib import sha256
from types import ModuleType

PARENT = "6e22c78dda216fbea4f40a43d12e38dc20f7f26681d119b04cda9680776b1b7a"
SCATTER = "6251398644f310446680f1aef56922726a00bc3d632afcee405b0b9089e5f60a"

# The runner obtains its two tensors once during binding and checks their
# host digest against the certified permutation. The timed path only checks
# the identity of that pair. Each compiled module owns exactly one binding.
LAYOUT = '''from weakref import ref as _ref81
_order81 = None


def permutations(n,k=None):
    if n != _height81:
        raise ValueError("unbound four-piece height")
    return _quad81.permutations(n,k)


def indices(t,device,n,k=None):
    global _order81
    if n != _height81:
        raise ValueError("unbound four-piece height")
    pair = _quad81.indices(t,device,n,k)
    _order81 = (_ref81(pair[0]), _ref81(pair[1]))
    return pair


'''

GUARD = '''    if (trace or profile is not None or stream is None or type(order) is not tuple
            or len(order) != 2 or _order81 is None or type(k) is not int or k != 1920
            or _order81[0]() is not order[0] or _order81[1]() is not order[1]
            or d.get("packed_in") is not True or d.get("packed_out") is not True):
        raise ValueError("expected bound four-piece ALT frame")
'''


def need(ok, reason):
    if not ok:
        raise ValueError("flow81 "+reason)


def render(src):
    """Replace only the routing and cardinality of an exact join25.C body."""
    need(type(src) is str and sha256(src.encode()).hexdigest()==PARENT, "control source")
    import tri21_flow
    changes = (
        (tri21_flow.LAYOUT, LAYOUT),
        ('len(chunks) != 3:', 'len(chunks) != 4:'),
        ('(cut,cut,n-2*cut)', '(cut,cut,cut,n-3*cut)'),
        ('    packed_in = d.get("packed_in", False)\n',
         GUARD+'    packed_in = d.get("packed_in", False)\n'),
        ('not 0 < 2*k < n or k % 12:', 'n != _height81 or not 0 < 3*k < n:'),
        ('(idx[:k], idx[k:2*k], idx[2*k:])',
         '(idx[:k], idx[k:2*k], idx[2*k:3*k], idx[3*k:])'),
        ('pending = [{}, {}, {}]', 'pending = [{}, {}, {}, {}]'),
        ('    linear = t.nn.functional.linear\n',
         '    if main == stream:\n        raise ValueError("four-piece ALT requires two streams")\n'
         '    linear = t.nn.functional.linear\n'),
        ('for i in range(3):', 'for i in range(4):'),
        ('All three buffers', 'All four buffers'),
    )
    text = src
    for old,new in changes:
        need(text.count(old)==1, "control anchor")
        text = text.replace(old,new)
    check = text
    for old,new in reversed(changes):
        need(check.count(new)==1, "ambiguous candidate anchor")
        check = check.replace(new,old)
    need(check==src, "nonlocal change")
    return text


def compile_variant(src,route):
    """Return a frame-scoped module and its executable text SHA-256.

    Pass quad81.describe(n)[0] as route. No route string is interpolated
    into source. The pinned control and the variant use the same scatter.
    """
    text = render(src)
    # The captured runner initializes its own tw_stream during import.
    import smooth25
    import quad81
    need(quad81.source(smooth25.__file__)==SCATTER, "scatter source")
    need(type(route) is dict and set(route)=={"pieces","logical"} and
         type(route["pieces"]) is list and len(route["pieces"])==4 and
         all(type(x) is int for x in route["pieces"]), "route schema")
    n = sum(route["pieces"])
    expected,inverse = quad81.describe(n)
    need(quad81.width(n)==1920 and route==expected and
         quad81.identity(route)==quad81.identity(expected), "unverified route")
    rows,inv = quad81.permutations(n)
    need(inv==inverse and len(expected["logical"])==48, "inverse coverage")
    quad81.verify(n,expected["pieces"],rows,inv,expected["logical"])
    flow = ModuleType("flow81_quad")
    vars(flow).update(route=expected,scatter=smooth25.scatter,_quad81=quad81,_height81=n)
    exec(compile(text,"<flow81.compute>","exec"),vars(flow))
    need(flow.RESTORE=="select" and
         quad81.source(flow.reference.__file__)==quad81.PINS["tw_stream.py"] and
         flow.reference is getattr(smooth25.xy.base,"control",flow.reference), "runtime binding")
    flow.source_sha256 = sha256(text.encode()).hexdigest()
    return flow,flow.source_sha256
