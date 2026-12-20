"""Independent, read-only BA dot-product diagnostics for a single BF16 lane.

analyze(norm, weight, {"A": a, "R": r}) accepts two 5120-element BF16
tensors and named BF16 scalars. Python sequences and numbers are accepted
only when their values are exactly representable. No device arithmetic or
writes. The caller must bind the row, column and observed endpoints to the
service receipts. Matching a model of reduction order cannot identify the
actual device kernel or prove end-to-end equivalence.
"""
from hashlib import sha256
import math
import struct

K = 5120
# A finite BF16 is an integer times 2**-133. Products and partial sums below
# use 2**-266 units. Direct exact -> BF16 avoids double rounding via FP32.
SCALE = 266
UNIT = 1 << SCALE
TILES = (16, 32, 64, 128, 160, 256, 320, 512, 640, 1024, 1280, 2560)


def _host(x, vector):
    if hasattr(x, "detach"):
        if str(x.dtype) != "torch.bfloat16":
            raise ValueError("BF16 tensors required")
        if vector and tuple(x.shape) != (K,) or not vector and x.numel() != 1:
            raise ValueError("shape")
        cpu = x.detach().cpu()
        return cpu.tolist() if vector else cpu.item()
    return x


def _bits(x):
    if type(x) not in (float, int) or not math.isfinite(x):
        raise ValueError("finite scalar required")
    try:
        raw = struct.pack(">f", x)
    except OverflowError as e:
        raise ValueError("BF16 range") from e
    if raw[2:] != b"\x00\x00" or struct.unpack(">f", raw)[0] != x:
        raise ValueError("not a BF16 value")
    return int.from_bytes(raw[:2], "big")


def _int(code):
    """Signed integer in units of the smallest positive BF16."""
    exp = code >> 7 & 255
    mantissa = code & 127
    n = ((128 + mantissa) << (exp - 1)) if exp else mantissa
    return -n if code & 0x8000 else n


def _vector(x):
    v = _host(x, True)
    if not isinstance(v, (list, tuple)) or len(v) != K:
        raise ValueError("expected vector of length 5120")
    codes = [_bits(z) for z in v]
    return [_int(c) for c in codes], sha256(struct.pack("<5120H", *codes)).hexdigest()


def _round(n, precision=24):
    """Round common-unit integer directly to BF16 or FP32, ties to even."""
    magnitude = abs(n)
    shift = max(magnitude.bit_length() - precision, SCALE - 126 - (precision - 1))
    q, remainder = divmod(magnitude, 1 << shift)
    half = 1 << (shift - 1)
    if remainder > half or (remainder == half and q & 1):
        q += 1
    rounded = q << shift
    if rounded >= 1 << (SCALE + 128):
        raise ValueError("nonfinite rounded result")
    return -rounded if n < 0 else rounded


def _code(n):
    z = _round(n, 8)
    return 0x8000 if z == 0 and n < 0 else _bits(z / UNIT)


def _hex(code):
    return f"0x{code:04x}"


def _reference(n):
    code = _code(n)
    point = _int(code) << 133
    candidates = []
    for direction in (-1, 1):
        if not point:
            neighbor = 1 if direction > 0 else 0x8001
        else:
            neighbor = code + (direction if point > 0 else -direction)
        if neighbor & 0x7fff == 0x7f80:
            continue
        low, high = sorted((point, _int(neighbor) << 133))
        midpoint = (low + high) // 2
        candidates.append((abs(n - midpoint), low, high, midpoint))
    _, low, high, mid = min(candidates)
    # BF16 and FP32 both have exponent range [-126,127]. Inside each
    # adjacent BF16 interval there are 2**16 binary32 spacings.
    fp32_ulp = (high - low) >> 16
    fp64 = n / UNIT
    numerator, denominator = fp64.as_integer_ratio()
    return dict(fp64=fp64, fp64_exact=numerator * UNIT == n * denominator,
                nearest_bf16=point / UNIT, nearest_bits=_hex(code),
                boundary_bf16=[low / UNIT, high / UNIT], midpoint=mid / UNIT,
                signed_distance=(n - mid) / UNIT, tie=n == mid,
                signed_distance_bf16_ulp=(n - mid) / (high - low),
                signed_distance_fp32_ulp=(n - mid) / fp32_ulp)


def _fold(seq):
    acc = 0
    for v in seq:
        acc = _round(acc + v)
    return acc


def _tree(seq):
    while len(seq) > 1:
        pairs = [_round(seq[i] + seq[i+1]) for i in range(0, len(seq)-1, 2)]
        if len(seq) % 2:
            pairs.append(seq[-1])
        seq = pairs
    return seq[0]


def _orders(products):
    """Explicit FP32 rounding after each indicated add, including merges.

    dotN rounds once per accumulator update with N exact products.
    splitN sums contiguous groups of N rounded products by FP32 left fold.
    treeN uses a pairwise FP32 tree inside each group. Merge suffixes
    specify the outer reduction. No flush-to-zero or hidden extra precision.
    """
    rounded = [_round(x) for x in products]
    yield "forward", _fold(rounded)
    yield "reverse", _fold(reversed(rounded))
    yield "pairwise", _tree(rounded)
    for width in TILES:
        exact = [sum(products[i:i+width]) for i in range(0, K, width)]
        groups = [rounded[i:i+width] for i in range(0, K, width)]
        serial = [_fold(g) for g in groups]
        balanced = [_tree(g) for g in groups]
        yield f"dot{width}", _fold(exact)
        yield f"split{width}_forward", _fold(serial)
        yield f"split{width}_tree", _tree(serial)
        yield f"tree{width}_forward", _fold(balanced)


def analyze(norm, weight, observed):
    """Return JSON-safe diagnostic summaries, never vectors or service data."""
    if not isinstance(observed, dict) or len(observed) < 2:
        raise ValueError("at least two named observations required")
    if any(not isinstance(k, str) or not k or len(k) > 64 for k in observed):
        raise ValueError("invalid observation label")
    codes = {k: _bits(_host(v, False)) for k, v in observed.items()}
    x, nx = _vector(norm)
    w, nw = _vector(weight)
    products = [a*b for a, b in zip(x, w)]
    total = sum(products)
    ref = _reference(total)
    # fsum is an independent FP64 check. Each BF16 product is exactly
    # representable in FP64, even when it would be subnormal in FP32.
    fp64 = math.fsum(p / UNIT for p in products)
    if fp64 != ref["fp64"]:
        raise ArithmeticError("FP64 and exactly accumulated dot disagree")
    results = dict(_orders(products))
    orders = {name: _hex(_code(v)) for name, v in results.items()}
    details = {}
    for name, c in codes.items():
        ticks = _int(c) << 133
        hits = [k for k, h in orders.items() if h == _hex(c)]
        details[name] = dict(bits=_hex(c), value=ticks / UNIT,
                             nearest=ref["nearest_bits"] == _hex(c),
                             absolute_error=abs(ticks - total) / UNIT,
                             matched_orders=hits)
    nearest = sorted(k for k, d in details.items() if d["nearest"])
    covered = all(d["matched_orders"] for d in details.values())
    if len(set(codes.values())) == 1:
        verdict = "no_observed_split"
    elif covered:
        verdict = "all_observed_values_in_order_models"
    else:
        verdict = "order_models_incomplete"
    return dict(k=K, norm_sha256=nx, weight_sha256=nw, reference=ref,
                observed=details, nearest_labels=nearest, orders=orders,
                fp32_range=[min(results.values()) / UNIT, max(results.values()) / UNIT],
                classification=verdict, all_observed_reproduced=covered,
                hardware_order_identified=False, numerical_gate_passed=False,
                formal_performance=False)
