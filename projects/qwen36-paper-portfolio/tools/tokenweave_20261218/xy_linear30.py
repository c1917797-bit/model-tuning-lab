"""XY-Serve §5.1–3. One fixed-size output tile per program, no padded GM tensors."""
import triton
import triton.language as tl

GROUP = 1
TILE = (128, 128, 64)


@triton.jit
def _project(X, W, Out, Dest, M, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             GM: tl.constexpr, SCATTER: tl.constexpr):
    pid = tl.program_id(0)
    nm = tl.cdiv(M, BM)
    nn = N // BN
    first = pid // (GM * nn) * GM
    span = tl.minimum(nm - first, GM)
    inner = pid % (GM * nn)
    im = first + inner % span
    jn = inner // span
    i = im * BM + tl.arange(0, BM)
    j = jn * BN + tl.arange(0, BN)
    good = i < M
    k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for it in range(0, K // BK):
        off = it * BK + k
        x = tl.load(X + i[:, None] * K + off[None, :], mask=good[:, None], other=0.0)
        wt = tl.load(W + j[:, None] * K + off[None, :])
        acc = tl.dot(x, tl.trans(wt), acc)
    if SCATTER:
        dst = tl.load(Dest + i, mask=good, other=0)
        tl.store(Out + dst[:, None] * N + j[None, :], acc.to(tl.bfloat16), mask=good[:, None])
    else:
        tl.store(Out + i[:, None] * N + j[None, :], acc.to(tl.bfloat16), mask=good[:, None])


def invoke(x, w, out, *, group=GROUP, dest=None):
    """dest is a prevalidated device slice of a host-checked full permutation."""
    import torch
    m, k = x.shape
    n, wk = w.shape
    bm, bn, bk = TILE
    if not (group in (1, 4, 8) and k == wk and min(m,n,k) > 0 and n%bn == k%bk == 0
            and out.dim() == 2 and out.shape[1] == n and len(out) >= m
            and x.device.type == "npu" and all(t.device == x.device and t.is_contiguous()
                and t.dtype == torch.bfloat16 for t in (x,w,out))
            and max(t.numel() for t in (x,w,out)) < 2**31
            and len({t.untyped_storage().data_ptr() for t in (x,w,out)}) == 3):
        raise ValueError("unsupported GEMM geometry")
    if dest is not None and not (dest.shape == (m,) and dest.device == x.device and
                                 dest.dtype == torch.int32 and dest.is_contiguous()):
        raise ValueError("invalid row map")
    count = triton.cdiv(m,bm)*(n//bn)
    _project[(count,)](x,w,out,dest if dest is not None else x,m,n,k,bm,bn,bk,group,dest is not None)
    return out


def linear(x,w):
    return invoke(x,w,x.new_empty((len(x),len(w))))
