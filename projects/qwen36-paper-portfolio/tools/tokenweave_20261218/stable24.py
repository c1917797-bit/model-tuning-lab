"""Screen two existing BA GEMM paths using the same normalized logical rows.

SamePath §4.4 https://arxiv.org/html/2612.11575v1#S4.SS4 discusses invariant
per-row reduction order and pinned backend dispatch. TBIK §4
https://arxiv.org/html/2511.17826v1#S4 aligns reduction trees across TP sizes.
Here BA is column-parallel at fixed TP4. No TP reduction is involved. Both
shapes below are Ascend experiments, with no assertion about CANN's K tree.

Call evaluate(torch, model, row, norm) inside cause24.probe. Independently
check each native digest against the original cause24 A/R/solo values and
the service references before interpreting a candidate. No device selection,
timing or model writes. Other requests' rows are zero controls.
"""
from hashlib import sha256

LABELS=("A","R","solo")
CELL=64
COLUMNS=128
N=24
K=5120


def check(ok,label):
    if not ok:
        raise ValueError(label)


def _host(t,result,q):
    check(tuple(result.shape)==(q,N) and result.dtype==t.bfloat16,"BA output ABI")
    x=result.detach().cpu().contiguous()
    check(bool(t.isfinite(x).all()),"nonfinite BA output")
    return x.view(t.int16)


def _bits(t,x):
    return sha256(memoryview(x.view(t.uint8).numpy()).cast("B")).hexdigest()


def _diff(x,y):
    mask=x!=y
    n=int(mask.sum())
    return dict(values=n,rows=int(mask.any(dim=1).sum()),
                first=mask.nonzero()[0].tolist() if n else None,
                b_values=int(mask[:,:N//2].sum()),a_values=int(mask[:,N//2:].sum()))


def _summary(t,variant,native):
    hashes={k:_bits(t,variant[k]) for k in LABELS}
    checks={k:_diff(variant[k],native[k]) for k in LABELS}
    a,r,solo=(checks[k]["values"]==0 for k in LABELS)
    invariant=len(set(hashes.values()))==1
    return dict(sha256=hashes,checks=checks,invariant=invariant,
                matches_A=a,matches_R=r,matches_solo=solo,matches_both=a and r,
                invariant_and_matches_both=invariant and a and r)


def evaluate(t,m,row,norm):
    """One segment, one TP rank. Compare every BF16 bit, including signed zero."""
    start,q=row["start"],row["q"]
    check(type(start) is int and type(q) is int and 0<=start<start+q<=65536
          and q<=8064 and len(row["loc"])==2,"segment")
    w=m.weights["ba"]
    check(norm.device==w.device and norm.dtype==w.dtype==t.bfloat16 and
          tuple(norm.shape)==(q,K) and norm.is_contiguous() and tuple(w.shape)==(N,K),
          "normalized rows or rank BA weight ABI")
    layouts=(*row["loc"],(0,q))
    for offset,total in layouts:
        check(type(offset) is int and type(total) is int and
              0<=offset<offset+q<=total<=8064,"physical layout")
    # Left/right fringe rows belong to *this request's* absolute 64-row grid.
    # Each row contracts K independently. Dummy rows never use a neighbour.
    left=start%CELL
    blocks=(left+q+CELL-1)//CELL
    results={k:{} for k in ("native","pad128","bmm64")}
    with t.inference_mode():
        padded=w.new_zeros((COLUMNS,K))
        padded[:N].copy_(w)
        # One BMM per placement. Materialize the small repeated weights once
        # so the backend never needs to accept a zero batch stride.
        batched=w.unsqueeze(0).expand(blocks,N,K).contiguous().transpose(1,2)
        for label,(offset,total) in zip(LABELS,layouts):
            frame=norm.new_zeros((total,K))
            active=frame[offset:offset+q]
            active.copy_(norm)
            original=m.gemm(frame,w,None)
            check(tuple(original.shape)==(total,N),"native BA frame")
            results["native"][label]=_host(t,original[offset:offset+q],q)
            wide=m.gemm(frame,padded,None)
            check(tuple(wide.shape)==(total,COLUMNS),"padded BA frame")
            results["pad128"][label]=_host(t,wide[offset:offset+q,:N],q)
            grid=norm.new_zeros((blocks*CELL,K))
            grid[left:left+q].copy_(active)
            out=t.bmm(grid.view(blocks,CELL,K),batched)
            check(tuple(out.shape)==(blocks,CELL,N),"batched BA cells")
            results["bmm64"][label]=_host(t,out.reshape(-1,N)[left:left+q],q)
            del active,frame,original,wide,grid,out
    native=results.pop("native")
    return dict(native={k:_bits(t,x) for k,x in native.items()},
                native_invariant=len({_bits(t,x) for x in native.values()})==1,
                methods={name:_summary(t,rows,native) for name,rows in results.items()},
                grid=dict(rows=CELL,blocks=blocks,left=left,right=blocks*CELL-left-q),
                padded_columns=COLUMNS,formal_performance=False,numerical_gate_passed=False)
