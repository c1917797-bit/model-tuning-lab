"""Rank-0 terminal projections for the four retained 32K mixed frames.

Call frames(candidate, 'npu:0') on the device already selected by MAIN.
Keep tw_inputs and its capture helpers on PYTHONPATH. This replays only the
captured norm2 -> QKV/QKVZ edge. It never runs TP collectives, changes BA,
writes a file, or proves that a new kernel or full model is correct.
"""
from hashlib import sha256
import json
from pathlib import Path

import torch

import tri21_flow
import tw_capture
import tw_inputs
from tw_capture import check

# depth_replay.CAPTURE, including the metadata digests of all four ranks.
CAPTURE = "8331460ac2dc1a241ab1abb1256a259aae3a367e2faf6865588d8bc0db8ee04b"
FRAMES = ((17, 3, 7184), (35, 2, 7200), (48, 19, 7722), (55, 14, 7218))


def _layout(n):
    """Packed row -> logical destination, and parent C's inverse runs."""
    check(n in {r for _, _, r in FRAMES}, "unknown 32K frame height")
    k = tri21_flow.width(n)
    check(k == ((n + 576) // 1152) * 384 and 0 < 2*k < n, "three-piece cut")
    m = k // 12
    zones = [(n*j + 11) // 12 for j in range(13)]
    # The first two slices of every HCCL zone have equal width. The
    # crossing row belongs to the third slice, as in tri21_flow.LAYOUT.
    heads = [[i for z in zones[:-1] for i in range(z+s, z+s+m)] for s in (0, m)]
    used = set(heads[0] + heads[1])
    order = heads[0] + heads[1] + [i for i in range(n) if i not in used]
    spans = []
    tail = 0
    for j in range(12):
        count = zones[j+1] - zones[j] - 2*m
        check(count > 0, "empty tail span")
        spans.extend(((0, j*m, m), (1, j*m, m), (2, tail, count)))
        tail += count
    restored = [order[i*k + offset + p] for i, offset, length in spans for p in range(length)]
    check(tail == n-2*k and len(order) == n and restored == list(range(n)), "row mapping")
    return k, order, spans


def _read(folder, step, name, info, shape):
    """Read only the three selected tensors, rechecking the bytes consumed."""
    check(info["shape"] == list(shape), "shape changed: " + name)
    data = bytearray(tw_inputs.raw(folder, step, name, info).read_bytes())
    check(sha256(data).hexdigest() == info["sha256"], "changed capture: " + name)
    return torch.frombuffer(data, dtype=torch.int16).view(torch.bfloat16).reshape(shape)


def _same(actual, expected, label):
    check(actual.shape == expected.shape and actual.dtype == expected.dtype == torch.bfloat16,
          label + " geometry")
    a = actual.detach().cpu().contiguous()
    b = expected.detach().cpu().contiguous()
    check(torch.equal(a.view(torch.int16), b.view(torch.int16)) and bool(torch.isfinite(a).all()),
          label + " nonfinite or BF16 mismatch")


def _pack(norm2):
    k, order, spans = _layout(len(norm2))
    idx = torch.tensor(order, dtype=torch.long, device=norm2.device)
    xs = [torch.index_select(norm2, 0, part) for part in idx.split((k, k, len(order)-2*k))]
    return xs, order, spans


def _parent(xs, w, spans):
    # Three unmodified linear calls and cross26's single 36-view merge.
    parts = [torch.nn.functional.linear(x, w) for x in xs]
    return torch.cat([parts[i].narrow(0, start, size) for i, start, size in spans], dim=0)


@torch.no_grad()
def _project(root, frame, device, npu):
    step, layer, n = frame["step"], frame["layer"], frame["rows"]
    folder = Path(root) / tw_inputs.PLUGIN / "rank-0"
    tw_inputs.private(folder)
    path = folder / f"{step}.json"
    check(not path.is_symlink(), "manifest link")
    data = path.read_bytes()
    check(sha256(data).hexdigest() == frame["metadata"][0], "rank-0 metadata drift")
    meta = json.loads(data)
    check((meta["step"], meta["rank"], meta["layer"], sum(meta["q"])) ==
          (step, 0, layer, n), "wrong rank or step")
    info = meta["tensors"]
    shapes = tw_inputs.shapes(n, layer)
    def read(key):
        return _read(folder, step, key, info[key], shapes[key])
    norm2 = read("norm2").to(device)
    w = read("wq").to(device)
    q = read("q")
    fmt = info["wq"]["fmt"]
    check(fmt in (2, 29), "unsupported captured Q weight layout " + str(fmt))
    xs, order, spans = _pack(norm2)
    check(all(x.is_contiguous() and x.storage_offset() == 0 and
              x.dtype == torch.bfloat16 and x.device == device and
              int(npu.get_npu_format(x)) == 2 for x in (*xs, w)), "expected ND BF16")
    if fmt == 29:
        # The capture stores logical BF16 values. Do not feed NZ bytes to
        # an ND-only kernel or silently substitute ND for the parent's NZ.
        nz = npu.npu_format_cast(w, 29)
        check(int(npu.get_npu_format(nz)) == 29, "NZ weight was not restored")
        _same(_parent(xs, nz, spans), q, f"step {step} NZ vs capture")
    ref = _parent(xs, w, spans)
    _same(ref, q, f"step {step} ND vs capture")
    return step, xs, w, order, ref


def frames(root, device):
    """Yield (step, [x1,x2,x3], w[N,5120], packed_to_logical, ref[n,N]).

    The three x tensors are contiguous ND BF16. For packed row i,
    output[packed_to_logical[i]] must equal linear(cat(xs),w)[i] in
    mathematical notation. The actual BF16 oracle uses three separate
    GEMMs and is checked against the independently captured native output.
    The capture always comes from rank 0. The destination may be any one
    admitted physical card in 2..5, with no distributed initialization.
    """
    import torch_npu
    logical = torch.npu.current_device()
    dev = torch.device("npu", device) if type(device) is int else torch.device(device)
    check(dev.type == "npu" and dev.index in (None, logical) and
          tw_capture.physical(logical) in range(2, 6), "wrong replay device")
    dev = torch.device("npu", logical)
    plan = tw_inputs.plan(root, hash_rank=0)
    check(plan["plan_sha"] == CAPTURE and
          tuple((f["step"], f["layer"], f["rows"]) for f in plan["frames"]) == FRAMES,
          "unexpected capture")
    for frame in plan["frames"]:
        check(frame["native_agrees"] and torch.npu.current_device() == logical,
              "native mismatch or device changed")
        yield _project(root, frame, dev, torch_npu)
