"""XY-Serve 2412.18106v1 §5.1/2/4, one 6Q:1KV attention shard.

Standalone, synthetic CRC input. Q and K are *already* normalized and
positioned. The ABI is fused post-transform [token, Q0..Q5,K,V, 256]. It
does not consume raw Qwen projection/gate values or update the KV cache.
Read-only cached history comes from a distinct page table. The current
causal suffix is consumed directly from the fused input. No model hooks.

After MAIN admission in the target interpreter:
  python -B xy_attn30.py --device 0
Exit 2 records a numerical rejection. A toolchain/dispatch error is distinct.
"""
import argparse
from dataclasses import dataclass
import hashlib
import itertools
import json
from pathlib import Path

import torch

try:
    import triton
    import triton.language as tl
except ModuleNotFoundError as e:
    if e.name != "triton":
        raise
    triton = None  # CPU-side plan and reference tests only.


if triton is not None:

    @triton.jit
    def _step30(q, k, v, visible, mx, den, acc):
        # BF16 cube inputs, FP32 reductions and streaming state.
        scores = tl.dot(q, tl.trans(k)) * 0.0625
        scores = tl.where(visible, scores, -1.0e30)
        nxt = tl.maximum(mx, tl.max(scores, 1))
        alpha = tl.exp(mx - nxt)
        probs = tl.where(visible, tl.exp(scores - nxt[:, None]), 0.0)
        pv = tl.dot(probs.to(tl.bfloat16), v)
        return nxt, den * alpha + tl.sum(probs, 1), acc * alpha[:, None] + pv

    @triton.jit
    def _paged30(Fused, K, V, Table, Jobs, Out,
                 SK: tl.constexpr, SV: tl.constexpr, ST: tl.constexpr,
                 B: tl.constexpr, D: tl.constexpr, PAGE: tl.constexpr):
        pid = tl.program_id(0)
        head = pid % 6
        job = Jobs + (pid // 6) * 5
        slot = tl.load(job)
        start = tl.load(job + 1)
        n = tl.load(job + 2)
        past = tl.load(job + 3)
        off = tl.load(job + 4)
        src = Fused + start * (8 * D)
        row = off + tl.arange(0, B)
        chan = tl.arange(0, D)
        qp = tl.make_block_ptr(base=src + head * D, shape=(n, D),
                               strides=(8 * D, 1), offsets=(off, 0),
                               block_shape=(B, D), order=(1, 0))
        q = tl.load(qp, boundary_check=(0,), padding_option="zero")
        mx = tl.full((B,), -1.0e30, tl.float32)
        den = tl.zeros((B,), tl.float32)
        acc = tl.zeros((B, D), tl.float32)

        # Each historical page is visited in its entirety, in B-row tiles.
        # Padding participates in neither the row max nor the normalizer.
        for j in range(0, ((past + PAGE - 1) // PAGE) * PAGE, B):
            page = tl.load(Table + slot * ST + j // PAGE)
            t = tl.arange(0, B)
            block = (j % PAGE + t[:, None]) * D + chan[None, :]
            kh = tl.load(K + page * SK + block)
            vh = tl.load(V + page * SV + block)
            live = (j + t) < past
            # Explicitly zero poisoned tail lanes before the cube operations.
            kh = tl.where(live[:, None], kh, 0.0).to(tl.bfloat16)
            vh = tl.where(live[:, None], vh, 0.0).to(tl.bfloat16)
            visible = (row[:, None] + past >= j + t[None, :]) & live[None, :]
            mx, den, acc = _step30(q, kh, vh, visible, mx, den, acc)

        # No query in this tile can see a subsequent tile of the suffix.
        for j in range(0, off + B, B):
            kp = tl.make_block_ptr(base=src + 6 * D, shape=(n, D),
                                   strides=(8 * D, 1), offsets=(j, 0),
                                   block_shape=(B, D), order=(1, 0))
            vp = tl.make_block_ptr(base=src + 7 * D, shape=(n, D),
                                   strides=(8 * D, 1), offsets=(j, 0),
                                   block_shape=(B, D), order=(1, 0))
            k = tl.load(kp, boundary_check=(0,), padding_option="zero")
            v = tl.load(vp, boundary_check=(0,), padding_option="zero")
            col = j + tl.arange(0, B)
            causal = (row[:, None] >= col[None, :]) & (col[None, :] < n)
            mx, den, acc = _step30(q, k, v, causal, mx, den, acc)

        # OProj expects [token,head,channel]. The stride is 6*D, not 8*D.
        op = tl.make_block_ptr(base=Out + start * (6 * D) + head * D,
                               shape=(n, D), strides=(6 * D, 1), offsets=(off, 0),
                               block_shape=(B, D), order=(1, 0))
        tl.store(op, (acc / den[:, None]).to(tl.bfloat16), boundary_check=(0,))


PAGE, DIM, TILE = 128, 256, 16
SEED = 301206
BF = torch.bfloat16


def check(ok, why):
    if not ok:
        raise ValueError(why)


@dataclass(frozen=True)
class HostPlan:
    queries: tuple
    histories: tuple

    def __post_init__(self):
        check(isinstance(self.queries, tuple) and isinstance(self.histories, tuple)
              and 0 < len(self.queries) == len(self.histories) <= 32, "batch")
        check(all(type(q) is int and type(h) is int and 0 < q <= q+h <= 66048
                  for q, h in zip(self.queries, self.histories)), "lengths")
        check(6 * sum((q + TILE - 1) // TILE for q in self.queries) <= 65535, "grid")

    def jobs(self):
        rows = []
        start = 0
        for slot, (q, h) in enumerate(zip(self.queries, self.histories)):
            rows.extend([slot, start, q, h, off] for off in range(0, q, TILE))
            start += q
        return torch.tensor(rows, device="cpu", dtype=torch.int32)


PLAN = HostPlan((2, 18, 17, 1), (259, 125, 0, 256))


def _validate(qkv, k_cache, v_cache, page_table, plan, out):
    t = sum(plan.queries)
    check(qkv.shape == (t, 8, DIM) and qkv.is_contiguous(), "QKV layout")
    check(out.shape == (t, 6, DIM) and out.is_contiguous(), "OProj layout")
    check(k_cache.shape == v_cache.shape and k_cache.ndim == 3 and
          tuple(k_cache.shape[1:]) == (PAGE, DIM), "cache shape")
    for x in (k_cache, v_cache):
        check(x.stride()[1:] == (DIM, 1) and x.stride(0) >= PAGE * DIM
              and 0 < x.stride(0) * len(x) < 2**31, "cache strides")
    check(all(x.dtype == BF and x.device == qkv.device
              for x in (qkv, k_cache, v_cache, out)), "storage")
    check(all(out.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
              for x in (qkv, k_cache, v_cache)), "output alias")
    check(page_table.device.type == "cpu" and page_table.ndim == 2 and
          page_table.dtype == torch.int32 and len(page_table) == len(plan.queries)
          and 0 < page_table.size(1) <= 8192, "host page table")
    for h, row in zip(plan.histories, page_table.tolist()):
        count = (h + PAGE - 1) // PAGE
        ids = row[:count]
        check(len(ids) == len(set(ids)) == count and
              all(0 <= p < len(k_cache) for p in ids), "invalid live page")


def launch(qkv, k_cache, v_cache, page_table, plan, out):
    """Checked diagnostic launcher. Host page IDs are validated before upload."""
    _validate(qkv, k_cache, v_cache, page_table, plan, out)
    check(qkv.device.type == "npu" and triton is not None, "Triton NPU required")
    table = page_table.contiguous().to(qkv.device)
    jobs = plan.jobs().to(qkv.device)
    _paged30[(6 * len(jobs),)](
        qkv, k_cache, v_cache, table, jobs, out, k_cache.stride(0),
        v_cache.stride(0), table.stride(0), TILE, DIM, PAGE)
    return out


def fixture():
    """Only 6 of 8 pages carry history. Physical IDs and row strides differ."""
    gen = torch.Generator(device="cpu").manual_seed(SEED)
    qkv = torch.randn((sum(PLAN.queries), 8, DIM), generator=gen).to(BF)
    table = torch.tensor([[7, 2, 5], [1, -1, -1], [-1, -1, -1], [6, 0, -1]],
                         dtype=torch.int32)
    stores = [torch.randn((8, 129, DIM), generator=gen).to(BF) for _ in range(2)]
    live = torch.zeros((8, 129), dtype=torch.bool)
    for r, h in enumerate(PLAN.histories):
        for j in range((h + PAGE - 1) // PAGE):
            live[table[r, j].item(), :min(PAGE, h-j*PAGE)] = True
    for x in stores:
        x[~live] = 512.0
    return qkv, stores, table, live


def dense_inputs(qkv, stores, table, plan):
    """Independent host gather and suffix append in sequence order."""
    chunks = []
    for slot, x in enumerate(qkv.split(plan.queries)):
        n = plan.histories[slot]
        idx = torch.arange(n)
        ids = table[slot, idx // PAGE].long()
        full = [torch.cat((buf[ids, idx % PAGE], x[:, 6+i]), dim=0)
                for i, buf in enumerate(stores)]
        chunks.append((x[:, :6], full[0], full[1]))
    return chunks


def reference64(chunks):
    out = []
    for q, k, v in chunks:
        s = (q.double().transpose(0, 1) @ k.double().T) / DIM**0.5
        blocked = torch.ones_like(s, dtype=torch.bool).triu(len(k) - len(q) + 1)
        p = torch.softmax(s.masked_fill(blocked, -torch.inf), dim=-1)
        out.append((p @ v.double()).transpose(0, 1))
    return torch.cat(out)


def native(chunks, device):
    """FIA uses its own complete contiguous cache, including *all* new rows."""
    import torch_npu
    qlens = list(itertools.accumulate(len(x[0]) for x in chunks))
    kvlens = [len(x[1]) for x in chunks]
    pages = [(s + PAGE - 1) // PAGE for s in kvlens]
    table = torch.arange(len(chunks) * max(pages), dtype=torch.int32).reshape(len(chunks), -1)
    kv = torch.zeros((2, table.numel(), PAGE, DIM), dtype=BF)
    for i, (_, k, v) in enumerate(chunks):
        lo = int(table[i, 0])
        for buf, data in zip(kv, (k, v)):
            buf[lo:lo+pages[i]].view(-1, DIM)[:len(data)].copy_(data)
    q = torch.cat([x[0] for x in chunks]).to(device)
    mask = torch.ones((2048, 2048), dtype=torch.bool).triu(1).to(device)
    result = torch_npu.npu_fused_infer_attention_score(
        query=q, key=kv[0].to(device), value=kv[1].to(device), block_table=table.to(device),
        block_size=PAGE, num_heads=6, num_key_value_heads=1, scale=0.0625,
        actual_seq_lengths=qlens, actual_seq_lengths_kv=kvlens, sparse_mode=3,
        input_layout="TND", atten_mask=mask)[0]
    return result.cpu()


def bitdiff(x, y):
    check(x.shape == y.shape and x.dtype == y.dtype == BF, "BF16 comparison")
    return int(torch.count_nonzero(x.contiguous().view(torch.int16) !=
                                   y.contiguous().view(torch.int16)))


def digest(x):
    return hashlib.sha256(x.contiguous().view(torch.uint8).numpy()).hexdigest()


def errors(y, ref):
    check(y.shape == ref.shape and bool(torch.isfinite(y).all()), "shape / nonfinite")
    delta = y.double() - ref
    return dict(max_abs=float(delta.abs().max()), rmse=float(delta.square().mean().sqrt()),
                # Operational PyTorch conversion, diagnostic only.
                torch_cast_bitdiff=bitdiff(y, ref.to(BF)))


def trial(qkv, stores, table, plan, device):
    packed = qkv.to(device)
    physical = [x.to(device) for x in stores]
    k, v = [x[:, :PAGE] for x in physical]
    check(k.stride(0) == v.stride(0) == 129 * DIM, "lost physical page gap")
    backing = torch.full((len(qkv)+2, 6, DIM), 37.0, dtype=BF)
    backing[1:-1].fill_(float("nan"))
    target = backing.to(device)
    launch(packed, k, v, table, plan, target[1:-1])
    torch.npu.synchronize()
    got = target.cpu()
    check(bitdiff(got[[0, -1]], backing[[0, -1]]) == 0, "output guard")
    check(all(bitdiff(x.cpu(), y) == 0 for x, y in zip([packed, *physical], [qkv, *stores])),
          "input mutated")
    check(bool(torch.isfinite(got).all()), "nonfinite or missing output")
    return got[1:-1]


def screen(logical):
    import torch_npu
    check(triton is not None, "Triton not installed")
    torch.npu.set_device(logical)
    check(torch.npu.current_device() == logical, "device binding")
    device = torch.device("npu", logical)
    torch.set_num_threads(1)
    qkv, stores, table, live = fixture()
    chunks = dense_inputs(qkv, stores, table, PLAN)
    ref = reference64(chunks)
    a = native(chunks, device)
    b = trial(qkv, stores, table, PLAN, device)
    repeat = trial(qkv, stores, table, PLAN, device)
    toxic = [x.masked_fill(~live[:, :, None], -512.0) for x in stores]
    tail = trial(qkv, toxic, table, PLAN, device)
    changed = qkv.clone()
    row = sum(PLAN.queries[:2]) - 1
    changed[row, 6:] *= -1
    causal = trial(changed, stores, table, PLAN, device)
    keep = torch.arange(len(b)) != row
    checks = dict(native=bitdiff(a, b), repeat=bitdiff(b, repeat), poison=bitdiff(b, tail),
                  causal=bitdiff(b[keep], causal[keep]))
    signal = bitdiff(b[row], causal[row])
    return dict(operator="xy_attn30", paper="2412.18106v1 §5.1, §5.2, §5.4",
                source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                torch=torch.__version__, torch_npu=torch_npu.__version__, triton=triton.__version__,
                logical=logical, seed=SEED, shape=list(qkv.shape), queries=PLAN.queries,
                histories=PLAN.histories, page=PAGE, stride=129*DIM, tile=TILE,
                page_table=table.tolist(), input_digests=[digest(x) for x in (qkv, *stores)],
                numel=b.numel(), native_digest=digest(a), candidate_digest=digest(b),
                native_vs_cpu64=errors(a, ref), candidate_vs_cpu64=errors(b, ref),
                differing_bf16_elements=checks, changed_last_row_elements=signal,
                exact_screen=not any(checks.values()) and signal > 0,
                synthetic=True, model_run=False, formal=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", type=int, default=0, help="Admitted logical NPU")
    result = screen(parser.parse_args().device)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if result["exact_screen"] else 2)
