"""Exact inverse of the three-piece TokenWeave row packing in tri21_flow.

In zone j, logical [ceil(j*n/12), ceil((j+1)*n/12)) consists of k/12
rows from each of the first two pieces followed by the remaining rows of
piece 2, including any fractional boundary. For g=gcd(n,12), advancing
12/g zones advances every logical index by exactly n/g. Thus each source
can be viewed in g identical groups. Interleaving the subviews with one
cat restores logical order without ever moving a BA row to a new position.

Inputs must already be on the consumer stream. As with the original cat,
the caller owns the handoff and release fences. No device metadata reads.
"""
from functools import lru_cache
from math import gcd


@lru_cache(maxsize=1024)
def _layout(n,k):
    if (type(n) is not int or type(k) is not int or n%2 or
            k<=0 or k%12 or n-2*k<12):
        raise ValueError("invalid three-piece geometry")
    g=gcd(n,12)
    z=12//g
    m=k//12
    lengths=(k,k,n-2*k)
    bounds=tuple((j*n+11)//12 for j in range(z+1))
    first=(m,)*z
    last=tuple(b-a-2*m for a,b in zip(bounds,bounds[1:]))
    sizes=(first,first,last)
    if min(last)<=0 or tuple(g*sum(s) for s in sizes)!=lengths:
        raise ValueError("incomplete zone")
    return g,lengths,sizes


def metadata(n,k):
    """JSON-ready. Each [piece, start, length] addresses axis 1 within a group."""
    groups,lengths,sizes=_layout(n,k)
    cursors=[0,0,0]
    views=[]
    for widths in zip(*sizes):
        for i,width in enumerate(widths):
            views.append([i,cursors[i],width])
            cursors[i]+=width
    return dict(n=n,k=k,groups=groups,zones_per_group=12//groups,
                piece_rows=list(lengths),rows_per_group=n//groups,
                views=views,view_count=len(views))


def merge(t,parts,n,k):
    """Return one contiguous [n,D] tensor from the three contiguous pieces."""
    g,lengths,sizes=_layout(n,k)
    parts=tuple(parts)
    if len(parts)!=3 or parts[0].ndim!=2:
        raise ValueError("expected three matrices")
    ref=parts[0]
    d=ref.shape[1]
    if d<=0 or any(x.shape!=(length,d) or x.dtype!=ref.dtype or x.device!=ref.device
                   or not x.is_contiguous() for x,length in zip(parts,lengths)):
        raise ValueError("incompatible piece shape, dtype, device or layout")
    chunks=tuple(x.view(g,-1,d).split(widths,dim=1) for x,widths in zip(parts,sizes))
    ordered=tuple(x for zone in zip(*chunks) for x in zone)
    return t.cat(ordered,dim=1).view(n,d)
