"""XY-Serve §5.2 page groups. Frozen synthetic input and FIA verdict from xy_attn30.

Use --kv-tile 128 to reproduce xy_pages30. In a 256/512 group compute
page-wide QK tiles and their shared streaming maximum before casting any
probabilities to BF16. SV accumulates across pages in FP32. Every page
uses the original bounded fused QKV and historical cache loads.
"""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch

import xy_attn30 as base
import xy_pages30 as single

PAGES_PIN = "fee96d70aa753fdd50cba0c4d02e2e5695920d58514dc9120c9b7416edd61d73"
TILES = (128, 256, 512)

if base.triton is not None:
    import triton
    import triton.language as tl
    from xy_pages30 import _read_rows30

    @triton.jit
    def _qk30(q, K, suffix, ids, j, row, past, end, SK: tl.constexpr,
              D: tl.constexpr, PAGE: tl.constexpr):
        page = tl.load(ids + j // PAGE)
        k = _read_rows30(K, suffix, page, j, past, end, SK, D, PAGE, PAGE)
        col = j + tl.arange(0, PAGE)
        visible = (col[None, :] < end) & (col[None, :] <= row[:, None])
        s = tl.dot(q, tl.trans(k)) * 0.0625
        return tl.where(visible, s, -1.0e30)

    @triton.jit
    def _sv30(acc, scores, top, V, suffix, ids, j, row, past, end,
              SV: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr):
        col = j + tl.arange(0, PAGE)
        visible = (col[None, :] < end) & (col[None, :] <= row[:, None])
        p = tl.where(visible, tl.exp(scores - top[:, None]), 0.0)
        mass = tl.sum(p, 1)
        page = tl.load(ids + j // PAGE)
        v = _read_rows30(V, suffix, page, j, past, end, SV, D, PAGE, PAGE)
        return tl.dot(p.to(tl.bfloat16), v, acc), mass

    @triton.jit
    def _pair30(Fused, K, V, Table, Jobs, Out, SK: tl.constexpr,
                SV: tl.constexpr, ST: tl.constexpr, M: tl.constexpr,
                D: tl.constexpr, PAGE: tl.constexpr, KV: tl.constexpr):
        pid = tl.program_id(0)
        head = pid % 6
        job = Jobs + (pid // 6) * 5
        ids = Table + tl.load(job) * ST
        start = tl.load(job + 1)
        n = tl.load(job + 2)
        past = tl.load(job + 3)
        off = tl.load(job + 4)
        src = Fused + start * (8 * D)
        qp = tl.make_block_ptr(base=src + head * D, shape=(n, D),
                               strides=(8 * D, 1), offsets=(off, 0),
                               block_shape=(M, D), order=(1, 0))
        q = tl.load(qp, boundary_check=(0,), padding_option="zero")
        mx = tl.full((M,), -1.0e30, tl.float32)
        den = tl.zeros((M,), tl.float32)
        acc = tl.zeros((M, D), tl.float32)
        row = past + off + tl.arange(0, M)
        end = past + tl.minimum(n, off + M)
        ck = src + 6 * D
        cv = src + 7 * D

        # No 256x256 or 512x256 K/V tile. The only cross-page temporaries
        # are 16x128 score tiles and the shared row state.
        for j in range(0, end, KV):
            s0 = _qk30(q, K, ck, ids, j, row, past, end, SK, D, PAGE)
            s1 = _qk30(q, K, ck, ids, j+PAGE, row, past, end, SK, D, PAGE)
            top = tl.maximum(mx, tl.maximum(tl.max(s0, 1), tl.max(s1, 1)))
            if KV == 512:
                s2 = _qk30(q, K, ck, ids, j+2*PAGE, row, past, end, SK, D, PAGE)
                s3 = _qk30(q, K, ck, ids, j+3*PAGE, row, past, end, SK, D, PAGE)
                top = tl.maximum(top, tl.maximum(tl.max(s2, 1), tl.max(s3, 1)))
            alpha = tl.exp(mx - top)
            acc = acc * alpha[:, None]
            acc, z0 = _sv30(acc, s0, top, V, cv, ids, j, row, past, end, SV, D, PAGE)
            acc, z1 = _sv30(acc, s1, top, V, cv, ids, j+PAGE, row, past, end, SV, D, PAGE)
            z = z0 + z1
            if KV == 512:
                acc, z2 = _sv30(acc, s2, top, V, cv, ids, j+2*PAGE, row, past, end, SV, D, PAGE)
                acc, z3 = _sv30(acc, s3, top, V, cv, ids, j+3*PAGE, row, past, end, SV, D, PAGE)
                z = z + (z2 + z3)
            den = den * alpha + z
            mx = top

        op = tl.make_block_ptr(base=Out + start * (6 * D) + head * D,
                               shape=(n, D), strides=(6 * D, 1), offsets=(off, 0),
                               block_shape=(M, D), order=(1, 0))
        tl.store(op, (acc / den[:, None]).to(tl.bfloat16), boundary_check=(0,))


def group_table(table, plan, kv_tile):
    base.check(type(kv_tile) is int and kv_tile in TILES, "invalid group")
    ids = single.pages(table, plan)
    group = kv_tile // base.PAGE
    extra = -ids.size(1) % group
    # Suffix-only and entirely masked pages consume no historical payload.
    # Their index slots must still be valid for the fixed-width group loop.
    return torch.nn.functional.pad(ids, (0, extra), value=0)


def launch(qkv, k_cache, v_cache, page_table, plan, out, *, kv_tile=256):
    base.check(type(kv_tile) is int and kv_tile in TILES, "invalid group")
    if kv_tile == 128:
        return single.launch(qkv, k_cache, v_cache, page_table, plan, out)
    base._validate(qkv, k_cache, v_cache, page_table, plan, out)
    base.check(qkv.device.type == "npu" and base.triton is not None, "Triton NPU required")
    base.check((base.PAGE, base.TILE, base.DIM) == (128, 16, 256), "geometry")
    table = group_table(page_table, plan, kv_tile).to(qkv.device)
    jobs = plan.jobs().to(qkv.device)
    _pair30[(6 * len(jobs),)](
        qkv, k_cache, v_cache, table, jobs, out, k_cache.stride(0), v_cache.stride(0),
        table.stride(0), base.TILE, base.DIM, base.PAGE, kv_tile)
    return out


def describe(a, b, plan, total):
    base.check(a.shape == b.shape == (sum(plan.queries), 6, 256)
               and a.dtype == b.dtype == base.BF, "expected BF16 TND outputs")
    bad = a.contiguous().view(torch.int16) != b.contiguous().view(torch.int16)
    records = []
    start = 0
    for slot, (n, history) in enumerate(zip(plan.queries, plan.histories)):
        block = bad[start:start+n]
        per_row = block.sum(dim=2)
        count = int(per_row.sum())
        first = None
        if count:
            flat = int(block.reshape(-1).to(torch.uint8).argmax())
            local, rest = divmod(flat, 6 * 256)
            head, channel = divmod(rest, 256)
            first = dict(row=local, tnd_row=start+local, head=head, channel=channel)
        records.append(dict(slot=slot, start=start, queries=n, history=history,
                            differing=count, first=first, by_row_head=per_row.tolist(),
                            by_head=per_row.sum(0).tolist()))
        start += n
    base.check(sum(r["differing"] for r in records) == total, "mismatch count drift")
    return records


def build_screen(kv_tile, observed):
    """Retain the two already-evaluated CPU outputs. Do not call FIA twice."""
    raw = Path(single.__file__).read_bytes().replace(b"\r\n", b"\n")
    base.check(sha256(raw).hexdigest() == PAGES_PIN, "xy_pages30 changed")
    base.check(type(kv_tile) is int and kv_tile in TILES, "invalid group")
    original = single.build_screen(128)  # checks the frozen native and trial source
    trial = single._bind(base.trial, "launch", partial(launch, kv_tile=kv_tile))
    def record_native(*args):
        result = base.native(*args)
        observed.setdefault("native", result)
        return result
    def record_trial(*args):
        result = trial(*args)
        observed.setdefault("candidate", result)
        return result
    return single._bind(single._bind(original, "trial", record_trial), "native", record_native)


def screen(device, kv_tile=256):
    observed = {}
    report = build_screen(kv_tile, observed)(device)
    for name in ("native", "candidate"):
        base.check(base.digest(observed[name]) == report[name+"_digest"], "output identity")
    requests = describe(observed["native"], observed["candidate"], base.PLAN,
                        report["differing_bf16_elements"]["native"])
    report.update(operator="xy_pairpages30", requests=requests,
                  kv_tile=kv_tile, logical_page=base.PAGE, group_pages=kv_tile // base.PAGE,
                  parent_source_sha256=report["source_sha256"], single_source_sha256=PAGES_PIN,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=0, help="Admitted logical NPU")
    cli.add_argument("--kv-tile", type=int, default=256, choices=TILES)
    args = cli.parse_args()
    result = screen(args.device, args.kv_tile)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if result["exact_screen"] else 2)
