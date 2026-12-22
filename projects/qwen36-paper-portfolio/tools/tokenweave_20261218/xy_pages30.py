"""XY-Serve §5.2: align the softmax update to the logical 128-row KV page.

The old 16-row trial is immutable. Use that trial's native FIA, host FP64,
fixtures, guards, mutation controls and verdict with a different kernel only.
A 64-row half-page trial must be explicitly requested and recorded separately.
"""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from types import FunctionType

import torch

import xy_attn30 as base

PARENT = "8333522aebf38ca1065c36ff056016d84b8c7d7aac344aad186aff150a3c8ce0"

if base.triton is not None:
    import triton
    import triton.language as tl

    @triton.jit
    def _read_rows30(Cache, Current, page, j, past, end,
                     stride: tl.constexpr, D: tl.constexpr,
                     PAGE: tl.constexpr, KV: tl.constexpr):
        lane = tl.arange(0, KV)
        d = tl.arange(0, D)
        pos = j + lane
        # The page table is extended with zero *indices* for suffix-only
        # pages. No cache payload is read from them. Actual cache IDs and
        # row widths have been validated by the original launcher contract.
        old = pos < past
        cached = tl.load(Cache + page * stride +
                         (j % PAGE + lane[:, None]) * D + d[None, :],
                         mask=old[:, None], other=0.0)
        # Bound even the masked address arithmetic to this request. A
        # negative suffix index must never access the preceding request.
        current = (pos >= past) & (pos < end)
        src = tl.minimum(tl.maximum(pos - past, 0), end - past - 1)
        fresh = tl.load(Current + src[:, None] * (8 * D) + d[None, :],
                        mask=current[:, None], other=0.0)
        return tl.where(old[:, None], cached, fresh).to(tl.bfloat16)

    @triton.jit
    def _combined30(Fused, K, V, Table, Jobs, Out,
                    SK: tl.constexpr, SV: tl.constexpr, ST: tl.constexpr,
                    M: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr, KV: tl.constexpr):
        pid = tl.program_id(0)
        head = pid % 6
        job = Jobs + (pid // 6) * 5
        slot = tl.load(job)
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

        # One streaming update for the whole page, including any boundary
        # between historical and newly projected rows inside that page.
        for j in range(0, end, KV):
            page = tl.load(Table + slot * ST + j // PAGE)
            k = _read_rows30(K, src + 6 * D, page, j, past, end, SK, D, PAGE, KV)
            scores = tl.dot(q, tl.trans(k)) * 0.0625
            col = j + tl.arange(0, KV)
            visible = (col[None, :] < end) & (col[None, :] <= row[:, None])
            scores = tl.where(visible, scores, -1.0e30)
            nxt = tl.maximum(mx, tl.max(scores, 1))
            alpha = tl.exp(mx - nxt)
            probs = tl.where(visible, tl.exp(scores - nxt[:, None]), 0.0)
            den = den * alpha + tl.sum(probs, 1)
            v = _read_rows30(V, src + 7 * D, page, j, past, end, SV, D, PAGE, KV)
            acc = acc * alpha[:, None] + tl.dot(probs.to(tl.bfloat16), v)
            mx = nxt

        op = tl.make_block_ptr(base=Out + start * (6 * D) + head * D,
                               shape=(n, D), strides=(6 * D, 1), offsets=(off, 0),
                               block_shape=(M, D), order=(1, 0))
        tl.store(op, (acc / den[:, None]).to(tl.bfloat16), boundary_check=(0,))


def pages(table, plan):
    """Preserve exactly the validated history IDs, never copy unused entries."""
    longest = max(q+h for q, h in zip(plan.queries, plan.histories))
    shape = (len(plan.queries), (longest + base.PAGE - 1) // base.PAGE)
    expanded = torch.zeros(shape, dtype=torch.int32, device="cpu")
    for slot, past in enumerate(plan.histories):
        count = (past + base.PAGE - 1) // base.PAGE
        expanded[slot, :count] = table[slot, :count]
    return expanded


def launch(qkv, k_cache, v_cache, page_table, plan, out, *, kv_tile=128):
    base._validate(qkv, k_cache, v_cache, page_table, plan, out)
    base.check(qkv.device.type == "npu" and base.triton is not None, "Triton NPU required")
    base.check(kv_tile in (128, 64) and base.PAGE == 128 and base.TILE == 16,
               "unsupported page geometry")
    table = pages(page_table, plan).to(qkv.device)
    jobs = plan.jobs().to(qkv.device)
    _combined30[(6 * len(jobs),)](
        qkv, k_cache, v_cache, table, jobs, out, k_cache.stride(0), v_cache.stride(0),
        table.stride(0), base.TILE, base.DIM, base.PAGE, kv_tile)
    return out


def _bind(fn, name, replacement):
    base.check(name in fn.__code__.co_names and name in fn.__globals__, "missing binding")
    return FunctionType(fn.__code__, {**fn.__globals__, name: replacement}, fn.__name__,
                        fn.__defaults__, fn.__closure__)


def build_screen(kv_tile):
    raw = Path(base.__file__).read_bytes().replace(b"\r\n", b"\n")
    base.check(sha256(raw).hexdigest() == PARENT, "original xy_attn30 changed")
    base.check(type(kv_tile) is int and kv_tile in (128, 64), "invalid KV tile")
    private_trial = _bind(base.trial, "launch", partial(launch, kv_tile=kv_tile))
    return _bind(base.screen, "trial", private_trial)


def screen(device, kv_tile=128):
    result = build_screen(kv_tile)(device)
    result["parent_source_sha256"] = result["source_sha256"]
    result.update(operator="xy_pages30", kv_tile=kv_tile, logical_page=base.PAGE,
                  source_sha256=sha256(Path(__file__).read_bytes()).hexdigest())
    return result


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=0, help="Admitted logical NPU")
    cli.add_argument("--kv-tile", type=int, default=128, choices=(128, 64))
    args = cli.parse_args()
    report = screen(args.device, args.kv_tile)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["exact_screen"] else 2)
