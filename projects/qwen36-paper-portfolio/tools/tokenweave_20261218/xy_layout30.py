"""Native-only TND FIA diagnostic on the frozen synthetic 13-slot decode.

No requests are reordered. The experiment controls page layout at the
operator API boundary. It cannot certify internal CANN copies or kernels.
"""
import argparse
from hashlib import sha256
import itertools
import json
from pathlib import Path

import torch

import xy_holdout30 as hold

a = hold.a
PIN = "4215c146e4c48c3bd816babe9c3042c969651d15b76591a9992d45dccbe85b1a"
STRIDES = (65536, 32768)
TAILS = (0, 512, -512, 0)


def views(storage, stride):
    a.check(stride in STRIDES and storage.ndim == 3 and storage.shape[1:] == (128, 256)
            and not len(storage) % 2 and storage.dtype == a.BF and storage.is_contiguous(),
            "cache backing")
    n = len(storage) // 2
    k, v = ((storage[::2], storage[1::2]) if stride == 65536 else
            (storage[:n], storage[n:]))
    a.check(k.stride() == v.stride() == (stride, 256, 1) and
            v.data_ptr() - k.data_ptr() == (32768 if stride == 65536 else n*32768)*2,
            "cache physical stride")
    return k, v


def fill(storage, chunks, table, stride, tail):
    """Build the full same-order history+suffix representation for native FIA."""
    a.check(type(tail) is int and tail in TAILS, "tail value")
    a.check(table.dtype == torch.int32 and table.shape[0] == len(chunks)
            and table.ndim == 2 and table.numel()*2 == len(storage)
            and torch.equal(table.flatten().sort().values, torch.arange(table.numel(),
                                                                          dtype=torch.int32)),
            "page permutation")
    storage.fill_(tail)
    k, v = views(storage, stride)
    for i, (_, key, value) in enumerate(chunks):
        n = len(key)
        count = (n+127)//128
        a.check(key.shape == value.shape == (n, 256) and 0 < count <= table.shape[1], "KV")
        ids = table[i, :count].long()
        for dst, src in ((k, key), (v, value)):
            pages, rows = divmod(n, 128)
            if pages:
                dst.index_copy_(0, ids[:pages], src[:pages*128].reshape(pages, 128, 256))
            if rows:
                dst[int(ids[-1]), :rows].copy_(src[-rows:])
    verify_host(storage, chunks, table, stride, tail)


def verify_host(storage, chunks, table, stride, tail):
    # Independent row-wise addressing, including every inactive position.
    k, v = views(storage, stride)
    rows = torch.arange(table.shape[1]*128)
    for i, (_, key, value) in enumerate(chunks):
        for buf, expected in ((k, key), (v, value)):
            got = buf[table[i, rows//128].long(), rows % 128]
            a.check(a.bitdiff(got[:len(expected)], expected) == 0, "active KV changed")
            a.check(bool((got[len(expected):] == tail).all()), "tail changed")


def verify_device(host, device):
    # Read back bounded pieces of the actual storage, including inactive rows.
    for i in range(0, len(host), 64):
        a.check(a.bitdiff(host[i:i+64], device[i:i+64].cpu()) == 0, "device KV changed")


def delta(x, y):
    a.check(x.dtype == y.dtype == a.BF and x.shape == y.shape == (25, 6, 256), "TND")
    bad = x.contiguous().view(torch.int16) != y.contiguous().view(torch.int16)
    counts = bad.sum(2)
    rows = counts.sum(1)
    return dict(total=int(rows.sum()), by_row=rows.tolist(), row22=int(rows[22]),
                row23=int(rows[23]), slot11=int(rows[22:24].sum()),
                slot11_by_head=counts[22:24].tolist())


def sequence(remap):
    for stride in STRIDES:
        for index, value in enumerate(TAILS):
            yield stride, value, False, index == 3
    if remap:
        for stride in STRIDES:
            yield stride, 0, True, False


def inputs():
    raw = Path(hold.__file__).read_bytes().replace(b"\r\n", b"\n")
    a.check(sha256(raw).hexdigest() == PIN, "frozen fixture changed")
    hold.verify([256, 512])
    plan, x, ids, stores, _ = hold.fixture("decode")
    a.check(plan.queries == (2,)*12+(1,) and plan.histories == hold.STARTS,
            "expected original request geometry")
    chunks = a.dense_inputs(x, stores, ids, plan)
    return chunks, [a.digest(buf) for buf in (x, *stores)], a.digest(ids)


@torch.no_grad()
def screen(logical, remap=False):
    import torch_npu
    torch.npu.set_device(logical)
    a.check(torch.npu.current_device() == logical, "device")
    torch.set_num_threads(1)
    device = torch.device("npu", logical)
    chunks, source, table_hash = inputs()
    qlens = list(itertools.accumulate(len(chunk[0]) for chunk in chunks))
    lengths = [len(k) for _, k, _ in chunks]
    a.check(qlens == list(range(2, 25, 2)) + [25] and lengths[11] == 33274
            and min(lengths) > 259*128 and max(lengths) <= 260*128, "active lengths")
    native = a.native(chunks, device)
    again = a.native(chunks, device)
    a.check(bool(torch.isfinite(native).all() and torch.isfinite(again).all()), "native")
    native_repeat = delta(native, again)
    q = torch.cat([chunk[0] for chunk in chunks])
    mask = torch.ones((2048, 2048), dtype=torch.bool).triu(1)
    ids = torch.arange(13*260, dtype=torch.int32).reshape(13, 260)
    query, causal, table = [x.to(device) for x in (q, mask, ids)]
    host = torch.empty((2*ids.numel(), 128, 256), dtype=a.BF)
    backing = torch.empty_like(host, device=device)
    records, zeros = [], {}
    for stride, tail, reverse, revisit in sequence(remap):
        layout = ids.flip(1) if reverse else ids
        table.copy_(layout)
        fill(host, chunks, layout, stride, tail)
        backing.copy_(host)
        key, value = views(backing, stride)
        kwargs = dict(query=query, key=key, value=value, block_table=table,
                      block_size=128, num_heads=6, num_key_value_heads=1, scale=0.0625,
                      actual_seq_lengths=qlens, actual_seq_lengths_kv=lengths, sparse_mode=3,
                      input_layout="TND", atten_mask=causal)
        def verify():
            a.check(a.bitdiff(q, query.cpu()) == 0 and torch.equal(mask, causal.cpu())
                    and torch.equal(layout, table.cpu()), "query/mask/table changed")
            verify_device(host, backing)
        verify()
        first = torch_npu.npu_fused_infer_attention_score(**kwargs)[0].cpu()
        second = torch_npu.npu_fused_infer_attention_score(**kwargs)[0].cpu()
        verify()
        a.check(bool(torch.isfinite(first).all() and torch.isfinite(second).all()), "nonfinite")
        zeros.setdefault(stride, first)
        records.append(dict(stride=stride, tail=tail, reverse_pages=reverse, revisit=revisit,
                            active_unchanged=True, page_table=a.digest(layout),
                            output=a.digest(first), repeated_output=a.digest(second),
                            vs_native=delta(native, first), repeat=delta(first, second),
                            vs_same_stride_zero=delta(zeros[stride], first)))
    a.check(torch.npu.current_device() == logical, "device drift")
    return dict(operator="xy_layout30", logical=logical, seed=hold.CASES["decode"][0],
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                fixture_sha256=PIN, input_digests=source, fixture_table=table_hash,
                torch=torch.__version__, torch_npu=torch_npu.__version__,
                query_sha256=a.digest(q), mask_sha256=a.digest(mask),
                query_ends=qlens, lengths=lengths, native_digest=a.digest(native),
                native_repeat=native_repeat, zero_layout_delta=delta(zeros[65536], zeros[32768]),
                cases=records, numel=native.numel(), synthetic=True, model_run=False,
                formal=False, timed=False, exact_screen=native_repeat["total"] == 0 and
                all(r["vs_native"]["total"] == r["repeat"]["total"] == 0 for r in records))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=0, help="Admitted logical device")
    cli.add_argument("--remap", action="store_true", help="Also reverse physical page IDs per slot")
    args = cli.parse_args()
    report = screen(args.device, args.remap)
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if report["exact_screen"] else 2)
