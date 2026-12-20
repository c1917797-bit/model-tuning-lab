"""Exhaustively check three-piece communication placement conditional on K64.

No claims about actual hardware at unobserved lengths, GEMMs, cache, or model
accuracy. Run next to the repository copies of tri21_flow and tw_stream.
"""
from bisect import bisect_right
from hashlib import sha256
import json
from pathlib import Path
import tri21_flow
import tw_stream


def boundaries(n):
    q=(1280*n+191)//192*64
    return tuple((j//3)*1280*n+(j%3)*q for j in range(13))


def signature(row, cuts):
    # A row spans at most one cut in the eligible range. The in-row cut
    # position and starting interval determine every word's zone.
    x=5120*row
    i=bisect_right(cuts,x)-1
    if i<0 or i>=12 or i<11 and cuts[i+2]<x+5120:
        raise ValueError("invalid row or multiple cuts")
    return i,min(5120,cuts[i+1]-x)


def compare(n,order,k):
    if sorted(order)!=list(range(n)) or k%12 or not 0<2*k<n:
        raise ValueError("invalid partition")
    whole=boundaries(n)
    lost,split=0,0
    for start,length in ((0,k),(k,k),(2*k,n-2*k)):
        local=boundaries(length)
        for i,logical in enumerate(order[start:start+length]):
            native=signature(logical,whole)
            if native[1]!=5120:
                split+=1
            if native!=signature(i,local):
                lost+=1
    return lost,split


def audit():
    scope={"reference":tw_stream}
    exec(compile(tri21_flow.LAYOUT,"<original permutation>","exec"),scope)
    mismatches=[]
    total=split=0
    widths=range(7168,8065,2)
    for n in widths:
        k=tri21_flow.width(n)
        order,inverse=scope["permutations"](n,k)
        if [order[i] for i in inverse]!=list(range(n)):
            raise ValueError("inverse map")
        bad,crossed=compare(n,order,k)
        if bad:
            mismatches.append([n,bad])
        total+=n
        split+=crossed
    files=[Path(m.__file__) for m in (tri21_flow,tw_stream)]+[Path(__file__)]
    pins={p.name:sha256(p.read_bytes().replace(b"\r\n",b"\n")).hexdigest() for p in files}
    return dict(conditional_on_k64=True,device_measurement=False,performance=False,
                widths=len(widths),rows=total,crossing_rows=split,mismatched_widths=mismatches,
                pins=pins)


if __name__=="__main__":
    result=audit()
    print(json.dumps(result,sort_keys=True))
    raise SystemExit(2 if result["mismatched_widths"] else 0)
