"""S83 fixed Triton candidate for the CODA paired-column GateUp epilogue.

One program owns both full-K products for the same output tile. The two
intermediate BF16 roundings are part of the ABI. Only probe writes them.
No runtime search, reference path, service hook or model state.
"""
import triton
import triton.language as tl


TILE = (64, 64, 64)
USE_DIV = True


@triton.jit
def _gate_up83(X, W, Out, Pre, M, N: tl.constexpr, K: tl.constexpr,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               DIV: tl.constexpr, SAVE: tl.constexpr):
    pid = tl.program_id(0)
    nn = N // BN
    i = (pid // nn) * BM + tl.arange(0, BM)
    j = (pid % nn) * BN + tl.arange(0, BN)
    good = i < M
    k = tl.arange(0, BK)
    gate_acc = tl.zeros((BM, BN), tl.float32)
    up_acc = tl.zeros((BM, BN), tl.float32)
    for it in range(0, K // BK):
        off = it * BK + k
        x = tl.load(X + i[:, None] * K + off[None, :], mask=good[:, None], other=0.0)
        wg = tl.load(W + j[:, None] * K + off[None, :])
        gate_acc = tl.dot(x, tl.trans(wg), gate_acc)
        wu = tl.load(W + (j[:, None] + N) * K + off[None, :])
        up_acc = tl.dot(x, tl.trans(wu), up_acc)

    gate_bf = gate_acc.to(tl.bfloat16)
    up_bf = up_acc.to(tl.bfloat16)
    if SAVE:
        tl.store(Pre + i[:, None] * (2 * N) + j[None, :], gate_bf, mask=good[:, None])
        tl.store(Pre + i[:, None] * (2 * N) + j[None, :] + N, up_bf, mask=good[:, None])

    gate = gate_bf.to(tl.float32)
    den = 1.0 + tl.exp(-gate)
    if DIV:
        silu = gate / den
    else:
        silu = gate * (1.0 / den)
    y = silu * up_bf.to(tl.float32)
    tl.store(Out + i[:, None] * N + j[None, :], y.to(tl.bfloat16), mask=good[:, None])


def _invoke(x, w, save):
    import torch
    import torch_npu

    bm, bn, bk = TILE
    n, k = 4352, 5120
    if not (bm in (32, 64, 128) and bn in (32, 64, 128) and bk in (32, 64, 128)
            and n % bn == k % bk == 0 and type(USE_DIV) is bool
            and x.dim() == 2 and x.shape[1] == k and tuple(w.shape) == (2*n, k)
            and x.device.type == "npu" and x.device == w.device
            and all(a.dtype == torch.bfloat16 and a.is_contiguous()
                    and int(torch_npu.get_npu_format(a)) == 2 for a in (x, w))):
        raise ValueError("S83 requires contiguous ND BF16 GateUp inputs on one NPU")
    m = x.shape[0]
    if not (m > 0 and (m + bm - 1) * (2*n) < 2**31):
        raise ValueError("S83 invalid row extent")
    grid = (triton.cdiv(m, bm) * (n // bn),)
    out = x.new_empty((m, n))
    pre = x.new_empty((m, 2*n)) if save else out
    _gate_up83[grid](x, w, out, pre, m, n, k, bm, bn, bk, USE_DIV, save)
    return (pre, out) if save else out


def linear(x, w):
    """Timed ABI. Writes only the BF16 SwiGLU result."""
    return _invoke(x, w, False)


def probe(x, w):
    """Untimed ABI. Returns the two BF16 halves in native order, then SwiGLU."""
    return _invoke(x, w, True)
