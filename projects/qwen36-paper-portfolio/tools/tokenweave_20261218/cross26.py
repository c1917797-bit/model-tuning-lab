"""Build the join25 C variant of tw22stack's tw_lean.py only.

The parent pins the ALT edge and the exact tri21_flow.LAYOUT selector.
The existing service caches one indices tuple per eligible height. Bind
the short list of inverse runs when creating that tuple, with no second
row walk, device readback or extra tensor lifetime. No BA placement change.
"""
from hashlib import sha256

PARENT_LEAN="bb5a966e8f73514189bb654124d3f8f33653ac382bca25b27009bd9e0a8b258d"
TRI_LAYOUT="9ae52f08395ec31f9a4bba5e9286ac0bd59bea3716488adeae1f2ef2db0af131"
INDEX='''def indices(t,device,n,k):
    return tuple(t.tensor(v,dtype=t.long,device=device) for v in permutations(n,k))


'''
BOUND='''from weakref import ref as _cross_ref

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


'''
SELECT='''    n = len(idx)
'''
LOOKUP='''    bound = _cross_orders.get((n,k))
    spans = (bound[2] if bound is not None and bound[0]() is idx and bound[1]() is inv
             else None)
'''
ANCHOR='''            if packed_out and key == "res2":'''
MERGE='''            if spans is not None and key in ("q","norm2"):
                pieces = tuple(piece[name] for piece in pending)
                out[key] = _cross_merge(t,pieces,spans)
                if key != "q":
                    release_on_origin()
                del pieces
                for piece in pending:
                    del piece[name]
                continue
'''


def projection(data:bytes)->bytes:
    if type(data) is not bytes or sha256(data).hexdigest()!=PARENT_LEAN:
        raise ValueError("expected sealed tw22stack tw_lean.py")
    src=data.decode("utf-8")
    start=src.index("def permutations(n,k):")
    end=src.index(INDEX,start)+len(INDEX)
    if sha256(src[start:end].encode()).hexdigest()!=TRI_LAYOUT:
        raise ValueError("tri21 selector drift")
    for anchor,replacement in ((INDEX,BOUND),(SELECT,SELECT+LOOKUP),(ANCHOR,MERGE+ANCHOR)):
        if src.count(anchor)!=1:
            raise ValueError("ambiguous tw_lean anchor")
        src=src.replace(anchor,replacement)
    compile(src,"<cross26.tw_lean>","exec")
    return src.encode()
