"""S129 fixed S30 CRC candidates, inspired by AdaptCore Common.

Consecutive MN tiles belong to a resident program. The flattened loop can
carry a BF16 operand pair across a tile boundary. This expresses a data
dependency only. It does not establish hardware overlap. The activation is
external to the linear ABI and remains the installed native SwiGLU.
"""
from pathlib import Path


# No CUDA stage option. Both arms use the default Ascend compiler pipeline.
VARIANTS = {
    "common": (128, 128, 128, False, None),
    "prefetch": (128, 128, 128, True, None),
    "common64": (128, 128, 64, False, None),
    "prefetch64": (128, 128, 64, True, None),
}


def render(name):
    """Standalone Python text for one immutable xy_linear30.py candidate."""
    if name not in VARIANTS:
        raise ValueError("unknown S129 variant")
    bm, bn, bk, ahead, stages = VARIANTS[name]
    if stages is not None:
        raise ValueError("invalid S129 compiler option")
    raw = Path(__file__).read_text(encoding="utf-8")
    marker = "\n# S129 standalone implementation\n"
    if raw.count(marker) != 1:
        raise ValueError("S129 implementation anchor")
    body = raw.split(marker)[1]
    src = ("import triton\nimport triton.language as tl\n"
           f"TILE = {(bm,bn,bk)!r}\nPREFETCH = {ahead!r}\n"+body)
    compile(src, "xy_linear30.py", "exec")
    return src


# Importing the generator on a CPU requires no Triton installation. The
# standalone files above require real Triton and contain no mock backend.
try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as ex:
    if ex.name != "triton":
        raise
    from types import SimpleNamespace
    triton = SimpleNamespace(jit=lambda fn: fn)
    tl = SimpleNamespace(constexpr=object())

TILE = VARIANTS["prefetch"][:3]
PREFETCH = True

# S129 standalone implementation
from functools import lru_cache


@triton.jit
def _pair129(X, W, M, tile, part, N: tl.constexpr, K: tl.constexpr,
             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
             TAIL: tl.constexpr):
    i = (tile // (N // BN)) * BM + tl.arange(0, BM)
    j = (tile % (N // BN)) * BN + tl.arange(0, BN)
    k = part * BK + tl.arange(0, BK)
    if TAIL:
        safe = tl.minimum(i, M - 1)
        x = tl.load(X + safe[:, None] * K + k[None, :], mask=i[:, None] < M, other=0.0)
    else:
        x = tl.load(X + i[:, None] * K + k[None, :])
    w = tl.load(W + j[:, None] * K + k[None, :])
    return x, w


@triton.jit
def _persist129(X, W, Out, M, N: tl.constexpr, K: tl.constexpr,
                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                PROGRAMS: tl.constexpr, AHEAD: tl.constexpr, TAIL: tl.constexpr):
    pid = tl.program_id(0)
    count = tl.cdiv(M, BM) * (N // BN)
    # Adjacent, disjoint intervals. PROGRAMS <= count, so even the last
    # program owns a valid first tile. No cross-program reduction.
    first = pid * (count // PROGRAMS) + tl.minimum(pid, count % PROGRAMS)
    stop = (pid + 1) * (count // PROGRAMS) + tl.minimum(pid + 1, count % PROGRAMS)
    steps = (stop - first) * (K // BK)
    if AHEAD:
        queued_x, queued_w = _pair129(X, W, M, first, 0, N, K, BM, BN, BK, TAIL)
    acc = tl.zeros((BM, BN), tl.float32)
    for pos in range(0, steps):
        tile = first + pos // (K // BK)
        part = pos % (K // BK)
        if AHEAD:
            x, w = queued_x, queued_w
            # At the last full-K segment, this loads part zero of the
            # following output tile. Do not fetch past this program's end.
            if pos + 1 < steps:
                next_tile = first + (pos + 1) // (K // BK)
                next_part = (pos + 1) % (K // BK)
                queued_x, queued_w = _pair129(X, W, M, next_tile, next_part, N, K, BM, BN, BK, TAIL)
        else:
            x, w = _pair129(X, W, M, tile, part, N, K, BM, BN, BK, TAIL)
        acc = tl.dot(x, tl.trans(w), acc)
        if part == K // BK - 1:
            i = (tile // (N // BN)) * BM + tl.arange(0, BM)
            j = (tile % (N // BN)) * BN + tl.arange(0, BN)
            if TAIL:
                safe = tl.minimum(i, M - 1)
                tl.store(Out + safe[:, None] * N + j[None, :], acc.to(tl.bfloat16), mask=i[:, None] < M)
            else:
                tl.store(Out + i[:, None] * N + j[None, :], acc.to(tl.bfloat16))
            acc = tl.zeros((BM, BN), tl.float32)


@lru_cache(maxsize=16)
def _cores129(device):
    import triton.runtime.driver as driver
    count = int(driver.active.utils.get_device_properties(device)["num_aicore"])
    if not 0 < count <= 65535:
        raise ValueError("invalid number of matrix cores")
    return count


def run(x, weight):
    """Contiguous ND BF16 [M,K] by [N,K] transpose. Allocate only [M,N]."""
    import torch
    import torch_npu
    bm, bn, bk = TILE
    if not (x.dim() == weight.dim() == 2 and x.device.type == "npu"
            and x.device == weight.device and x.device.index == torch.npu.current_device()
            and all(a.dtype == torch.bfloat16 and a.is_contiguous()
                    and int(torch_npu.get_npu_format(a)) == 2 for a in (x,weight))):
        raise ValueError("S129 requires contiguous ND BF16 inputs on the current NPU")
    m, k = x.shape
    n, wk = weight.shape
    if not (k == wk and (k,n) in ((5120,8704),(4352,5120)) and m > 0
            and k % bk == n % bn == 0 and max((m+bm-1)*max(k,n),n*k) < 2**31):
        raise ValueError("S129 unsupported projection or extent")
    programs = min(_cores129(x.device.index), triton.cdiv(m,bm)*(n//bn))
    out = x.new_empty((m,n))
    if int(torch_npu.get_npu_format(out)) != 2:
        raise ValueError("S129 output must be ND")
    _persist129[(programs,)](x,weight,out,m,n,k,bm,bn,bk,programs,PREFETCH,m%bm != 0)
    return out


linear = run
