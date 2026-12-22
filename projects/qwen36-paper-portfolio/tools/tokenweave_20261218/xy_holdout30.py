"""Frozen synthetic holdouts for XY-Serve §5.2, independent of kernel selection.

One admitted NPU. No model hooks, no timing claim, no changes to FIA outputs.
Only lengths match the 13-request step, never private model activations.
"""
import argparse
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import torch

import xy_attn30 as a
import xy_pages30 as p
import xy_pairpages30 as pair

PIN = "a2901a287849790cce01060f0cc2283753613ce8148e8c069eb84c36e621803a"
STARTS = (33228, 33232, 33236, 33242, 33246, 33250, 33254,
          33260, 33258, 33260, 33268, 33272, 33278)
CASES = {
    # seed, suffix counts, historical lengths
    "boundaries": (731951, (1, 2, 17, 3, 16, 19), (254, 254, 240, 508, 496, 494)),
    "thousand": (918607, (1, 5, 21, 2), (1022, 1019, 1004, 2047)),
    "decode": (847639, (2,)*12 + (1,), STARTS),
    "edge64": (625807, (1, 2, 1, 2), (32767, 32767, 65535, 65535)),
}
SUITES = {"short": ("boundaries", "thousand"), "long": ("decode", "edge64"),
          "decode": ("decode",), "edge64": ("edge64",)}


def verify(tiles):
    raw = Path(pair.__file__).read_bytes().replace(b"\r\n", b"\n")
    a.check(sha256(raw).hexdigest() == PIN, "frozen grouped-page source changed")
    a.check(tiles and len(set(tiles)) == len(tiles) and
            all(type(t) is int and t in (256, 512) for t in tiles), "invalid tile set")
    for t in tiles:
        pair.build_screen(t, {})  # verifies both earlier implementation digests


def fixture(case):
    seed, q, h = CASES[case]
    plan = a.HostPlan(q, h)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    qkv = torch.randn((sum(q), 8, 256), generator=gen).to(a.BF)
    counts = [(n+127)//128 for n in h]
    capacity = sum(counts) + 2
    perm = torch.randperm(capacity, generator=gen, dtype=torch.int32)
    ids = torch.full((len(q), max(counts)), -1, dtype=torch.int32)
    live = torch.zeros((capacity, 129), dtype=torch.bool)
    start = 0
    for i, count in enumerate(counts):
        pages = perm[start:start+count]
        ids[i, :count] = pages
        live[pages.long(), :128] = True
        live[int(pages[-1]), h[i]-(count-1)*128:] = False
        start += count
    a.check(int(live.sum()) == sum(h), "invalid generator layout")
    stores = []
    for _ in range(2):
        data = torch.empty((capacity, 129, 256), dtype=a.BF)
        for block in data.split(64):
            block.copy_(torch.randn(block.shape, generator=gen))
        data[~live] = 512.0
        stores.append(data)
    return plan, qkv, ids, stores, live


def difference(left, right, plan):
    count = a.bitdiff(left, right)
    return dict(differing=count, requests=pair.describe(left, right, plan, count))


def evaluate(case, device, tiles):
    plan, x, ids, stores, live = fixture(case)
    chunks = a.dense_inputs(x, stores, ids, plan)
    native = a.native(chunks, device)
    again = a.native(chunks, device)
    # Bound FP64 work to one request at a time even at the 64K boundary.
    ref = torch.cat([a.reference64([c]) for c in chunks])
    del chunks
    native_repeat = difference(native, again, plan)
    report = dict(case=case, seed=CASES[case][0], queries=plan.queries,
                  histories=plan.histories, total_kv=[n+h for n, h in zip(plan.queries, plan.histories)],
                  numel=native.numel(), native_digest=a.digest(native), native_repeat=native_repeat,
                  native_vs_cpu64=a.errors(native, ref), page_table_sha256=a.digest(ids),
                  input_digests=[a.digest(v) for v in (x, *stores)], groups=[],
                  between_groups=None)
    row = sum(plan.queries[:2])-1
    a.check(plan.queries[1] > 1, "causal test needs a predecessor")
    changed = x.clone()
    changed[row, 6:] *= -1
    keep = torch.arange(len(x)) != row
    outputs = []
    for tile in tiles:
        trial = p._bind(a.trial, "launch", partial(pair.launch, kv_tile=tile))
        b = trial(x, stores, ids, plan, device)
        repeat = trial(x, stores, ids, plan, device)
        # Reuse the same host allocation. Never mutate a live K/V element.
        for data in stores:
            data[~live] = -512.0
        tail = trial(x, stores, ids, plan, device)
        for data in stores:
            data[~live] = 512.0
        causal = trial(changed, stores, ids, plan, device)
        peer = difference(native, b, plan)
        checks = dict(native=peer["differing"], repeat=a.bitdiff(b, repeat),
                      poison=a.bitdiff(b, tail), causal=a.bitdiff(b[keep], causal[keep]))
        signal = a.bitdiff(b[row], causal[row])
        outputs.append(b)
        report["groups"].append(dict(kv_tile=tile, candidate_digest=a.digest(b),
                candidate_vs_cpu64=a.errors(b, ref), differing_bf16_elements=checks,
                requests=peer["requests"], changed_row=row, changed_last_row_elements=signal,
                exact_screen=not any(checks.values()) and signal > 0))
    if len(outputs) == 2:
        report["between_groups"] = difference(*outputs, plan)
    a.check([a.digest(v) for v in (x, *stores)] == report["input_digests"], "host input drift")
    report["exact_screen"] = (native_repeat["differing"] == 0 and
                              all(r["exact_screen"] for r in report["groups"]))
    return report


def screen(logical, suite, tiles):
    verify(tiles)
    import torch_npu
    torch.npu.set_device(logical)
    a.check(torch.npu.current_device() == logical, "device binding")
    torch.set_num_threads(1)
    device = torch.device("npu", logical)
    reports = [evaluate(case, device, tiles) for case in SUITES[suite]]
    a.check(torch.npu.current_device() == logical, "device drift")
    return dict(operator="xy_holdout30", suite=suite, logical=logical, kv_tiles=tiles,
                source_sha256=sha256(Path(__file__).read_bytes()).hexdigest(),
                kernel_sha256=PIN, page=128, stride=129*256, tile=16,
                torch=torch.__version__, torch_npu=torch_npu.__version__,
                triton=a.triton.__version__, cases=reports, synthetic=True,
                timed=False, model_run=False, formal=False,
                exact_screen=all(r["exact_screen"] for r in reports))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", type=int, default=0, help="Admitted logical NPU")
    cli.add_argument("--suite", choices=tuple(SUITES), default="short")
    cli.add_argument("--kv-tile", type=int, nargs="+", choices=(256, 512), default=[256, 512])
    args = cli.parse_args()
    result = screen(args.device, args.suite, args.kv_tile)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    raise SystemExit(0 if result["exact_screen"] else 2)
