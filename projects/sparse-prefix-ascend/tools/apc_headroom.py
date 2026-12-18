"""Sparse checkpoints beyond native APC. Offline row/byte bounds, never timing.

history reads repository summaries, not prompts. trace reads frozen token IDs
and native per-request HTTP receipts in place. Neither path emits a prompt.
"""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import lcm
from pathlib import Path


N, OUTPUT = 32, 512
PAGE, CAP = 128, 16384
KV_ROW = 16 * 2 * 256 * 2  # 16 FA layers, K/V, one head per TP4 rank, BF16
WEIGHTS, HBM = 55_562_855_904, 32 * 2**30
FROZEN = "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"


def require(ok, message):
    if not ok:
        raise ValueError(message)


def ceildiv(x, y):
    return (x + y - 1) // y


def capacity(length):
    """Conditional capacity if every request is resident through OUTPUT tokens."""
    room = (HBM - WEIGHTS // 4) // KV_ROW
    seq = length + OUTPUT
    deficit = max(0, N * seq - room)
    shared = ceildiv(deficit, N - 1)
    return dict(prompt=length, available_kv_rows=room, duplicate_rows_needed=deficit,
                one_group_min_depth=shared, one_group_page128=ceildiv(shared, PAGE) * PAGE,
                one_group_page896=ceildiv(shared, 896) * 896,
                no_sharing_residents=min(N, room // seq),
                ideal_16k_residents=min(N, (room - CAP) // (seq - CAP)),
                ideal_16k_bytes=WEIGHTS // 4 + KV_ROW * (N * seq - (N - 1) * CAP))


def lcp(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def prefix_profile(warm, requests):
    """The best non-self LCP is attained by a lexicographic neighbor.

    The sum over adjacent timed pairs counts each repeated page k-1 times
    in a group of k. This counts ideal physical KV sharing, not APC hits.
    """
    rows = requests + warm
    order = sorted(range(len(rows)), key=rows.__getitem__)
    depths = [0] * len(rows)
    for i, j in zip(order, order[1:]):
        d = lcp(rows[i], rows[j])
        depths[i], depths[j] = max(depths[i], d), max(depths[j], d)
    timed = [rows[i] for i in order if i < len(requests)]
    shared = sum(lcp(x, y) // PAGE * PAGE for x, y in zip(timed, timed[1:]))
    prebuilt = [max((lcp(x, y) for y in warm), default=0) for x in requests]
    return depths[:len(requests)], prebuilt, shared


def bounds(length, apc, depths, budget, native_page):
    """Allow perfect placement, simultaneous hits and no evictions.

    The compatible grid additionally requires a native page boundary and a
    full-budget chunk boundary from zero. Real leftover budgets can differ.
    """
    require(len(apc) == len(depths) > 0 and budget > 0 and native_page > 0, "geometry")
    require(all(type(a) is int and 0 <= a < length for a in apc), "APC receipt")
    require(all(0 <= d <= length for d in depths), "prefix length")
    grid = lcm(PAGE, native_page, budget)
    before = after = extra = compatible = kv_restore = pairs = pairs_saved = 0
    for a, d in zip(apc, depths):
        end = min(d, CAP, length - 2)
        candidate = max(a, end // PAGE * PAGE if end >= 1024 else 0)
        before += ceildiv(length - a, budget)
        after += ceildiv(length - candidate, budget)
        extra += candidate - a
        on_grid = end // grid * grid
        compatible += max(0, on_grid - a) if on_grid >= 1024 else 0
        if candidate > a:
            kv_restore += candidate * KV_ROW
        pairs += (length - a) * (length + a + 1) // 2
        pairs_saved += (candidate - a) * (candidate + a + 1) // 2
    return dict(after_apc=len(apc) * length - sum(apc), extra_rows_upper=extra,
                full_chunk_grid=grid, extra_rows_on_grid=compatible,
                native_request_chunks=before, ideal_request_chunks=after,
                native_causal_pairs=pairs, saved_causal_pairs_upper=pairs_saved,
                full_snapshot_restore_kv_bytes=kv_restore, tail_only_restore_kv_bytes=extra * KV_ROW)


def history():
    root = Path(__file__).resolve().parents[3] / ".agents/experiments"
    proof = json.loads((root / "exp-20261217-hypic-v030-mtp1.yaml").read_bytes())
    frame = json.loads((root / "exp-20261217-hypic-batch-attribution.yaml").read_bytes())
    require(proof["frozen_input_sha256"] == frame["input"] == FROZEN, "frozen input")
    require(proof["control"]["measured"] == N and
            proof["control"]["observed_prefix_tokens"] == 16128, "historical APC")
    require("common prefix 16390." in proof["reuse_audit"] and
            "APC 896, 8064 budget" in frame["model"], "historical geometry")
    # All requests reach the cap. No assumption about deeper pairwise overlap.
    rows = bounds(32768, [16128] * N, [16390] * N, 8064, 896)
    build = dict(one_snapshot_kv_bytes=CAP * KV_ROW,
                 tail_only_kv_bytes=(CAP - 16128) * KV_ROW,
                 from_apc_forced_cut_chunks=ceildiv(CAP-16128, 8064) + ceildiv(32768-CAP, 8064))
    return dict(source="historical summary only", input_sha256=FROZEN, Q32=rows,
                Q32_single_build=build, Q64=None, capacity=[capacity(x) for x in (32768, 65536)])


def receipt(directory, key, prompt):
    """Join the request body to its receipt by digest, not by candidate filename."""
    folder = directory / key
    record = json.loads((folder / "receipt.json").read_bytes())
    require(record["key"] == key and record["http_status"] == 200 and not record["error"]
            and record["finish_reasons"] == ["length"] and record["response_id"], "failed response")
    response = (folder / "response.sse").read_bytes()
    require(sha256(response).hexdigest() == record["sse_sha256"], "response digest")
    events = [line[5:].strip() for line in response.splitlines() if line.startswith(b"data:")]
    require(events and events[-1] == b"[DONE]", "incomplete event stream")
    messages = [json.loads(e) for e in events[:-1]]
    require(all(m["id"] == record["response_id"] for m in messages) and
            [m["usage"] for m in messages if m.get("usage")] == record["usage"],
            "response ID or usage mismatch")
    for path in folder.iterdir():
        if path.is_file() and path.name not in ("response.sse", "receipt.json"):
            raw = path.read_bytes()
            if sha256(raw).hexdigest() == record["request_sha256"]:
                body = json.loads(raw)
                require(body["prompt"] == prompt and body["max_tokens"] == OUTPUT and
                        body["model"] == "qwen38-27b", "request mismatch")
                break
    else:
        raise ValueError("missing request body for " + key)
    usage, = record["usage"]
    require(usage["prompt_tokens"] == len(prompt) and usage["completion_tokens"] == OUTPUT,
            "request geometry")
    return record["response_id"], usage["prompt_tokens_details"]["cached_tokens"]


def trace(inputs, pin, client, budget, native_page):
    raw = inputs.read_bytes()
    require(sha256(raw).hexdigest() == pin, "input digest")
    packet = json.loads(raw)
    warm, req = packet["warmup"], packet["requests"]
    require(len(req) == N, "expected 32 measured requests")
    length = len(req[0])
    require(length in (32768, 65536) and all(len(row) == length for row in req), "input lengths")
    require(all(isinstance(row, list) and all(type(t) is int and t >= 0 for t in row)
                for row in warm + req), "token IDs")
    seen, apc = set(), []
    for i, row in enumerate(req):
        rid, cached = receipt(client, f"request-{i:02}", row)
        require(rid not in seen, "duplicate response")
        seen.add(rid)
        apc.append(cached)
    best, early, shared = prefix_profile(warm, req)
    return dict(source="frozen inputs and native usage", input_sha256=pin, prompt=length,
                warmup_count=len(warm), budget=budget, native_page=native_page,
                apc_histogram=Counter(apc), deepest_peer_histogram=Counter(best),
                warmup_depth_histogram=Counter(early), ideal_duplicate_rows_page128=shared,
                capacity=capacity(length), warmup_sources=bounds(length, apc, early, budget, native_page),
                any_peer_including_later=bounds(length, apc, best, budget, native_page))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="mode", required=True)
    sub.add_parser("history")
    t = sub.add_parser("trace")
    t.add_argument("inputs", type=Path)
    t.add_argument("client", type=Path)
    t.add_argument("--sha256", required=True)
    t.add_argument("--budget", type=int, required=True)
    t.add_argument("--native-page", type=int, required=True)
    a = p.parse_args()
    data = history() if a.mode == "history" else trace(a.inputs, a.sha256, a.client, a.budget, a.native_page)
    print(json.dumps(data, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
