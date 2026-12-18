"""Independent, accelerator-free coverage check for a completed Q32 client.

Validates actual TP4 contribution by module. Does not certify speed, the
GDN recurrence, or complete HYPIC. A comparison uses already closed HTTP runs.
"""
from argparse import ArgumentParser
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import struct

MODULES = ("input_layernorm", "in_proj_qkvz", "in_proj_ba")
FROZEN = "d822f49d6d28fd33dc73e0217e925518044a928a898277006b63a4ea68b3ab99"
KEYS = ["warmup-00", "warmup-01"] + [f"request-{i:02}" for i in range(32)]


def check(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def tokens(ids):
    return sha(struct.pack(f"<{len(ids)}I", *ids))


def read_client(client, prompts):
    cases = {}
    for key, prompt in zip(KEYS, prompts):
        root = client/key
        body = (root/"request.json").read_bytes()
        wire = (root/"response.sse").read_bytes()
        rec = json.loads((root/"receipt.json").read_bytes())
        check(json.loads(body) == dict(model="qwen38-27b", prompt=prompt, temperature=0, top_p=1,
              seed=0, n=1, min_tokens=512, max_tokens=512, ignore_eos=True, stream=True,
              return_token_ids=True, stream_options={"include_usage": True}), "request "+key)
        check(rec["key"] == key and rec["request_sha256"] == sha(body) and rec["sse_sha256"] == sha(wire)
              and rec["http_status"] == 200 and not rec["error"], "HTTP binding "+key)
        payloads = [x[5:].strip() for x in wire.splitlines() if x.startswith(b"data:")]
        check(payloads and payloads.pop() == b"[DONE]", "missing DONE")
        replies = [json.loads(x) for x in payloads]
        choices = [c for r in replies for c in r.get("choices", [])]
        ids = [t for c in choices for t in (c.get("token_ids") or [])]
        usage, = [r["usage"] for r in replies if r.get("usage") is not None]
        check(rec["response_id"] and all("error" not in r and r.get("id") in (None, rec["response_id"])
              for r in replies) and any(r.get("id") == rec["response_id"] for r in replies)
              and all(c["index"] == 0 for c in choices)
              and [c["finish_reason"] for c in choices if c.get("finish_reason") is not None] == ["length"]
              and ids == rec["output_token_ids"] and len(ids) == 512 and all(type(t) is int and t >= 0 for t in ids)
              and usage["prompt_tokens"] == 32768 and usage["completion_tokens"] == 512
              and ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
              == (0 if key == "warmup-00" else 16128), "incomplete stream or APC "+key)
        cases[key] = dict(prompt=tokens(prompt), response=rec["response_id"], ids=ids,
                          start=rec["submit_ns"], end=rec["done_ns"])
    group = [cases[k] for k in KEYS[2:]]
    check(len({r["response"] for r in cases.values()}) == 34 and
          cases[KEYS[0]]["end"] <= cases[KEYS[1]]["start"] and
          cases[KEYS[1]]["end"] <= min(r["start"] for r in group) and
          max(r["start"] for r in group) < min(r["end"] for r in group), "warmup or concurrency")
    return cases


def inspect(ranks, cases, source, tail):
    check(len(ranks) == 4 and len({len(r) for r in ranks}) == 1 and all(ranks), "rank count")
    heads = [rows[0] for rows in ranks]
    check({r["physical"] for r in heads} == {2, 3, 4, 5} and len({r["pid"] for r in heads}) == 4
          and {r["logical"] for r in heads} == set(range(4)), "device mapping")
    for i, (head, rows) in enumerate(zip(heads, ranks)):
        check(all(r["rank"] == i and r["pid"] == head["pid"] > 0 for r in rows) and
              head["event"] == "init" and head["source"] == source and head["inputs"] == FROZEN
              and head["tail"] == tail and head["apc"] == 16128 and head["end"] == 16384
              and head["graph"] == "FULL_DECODE_ONLY" and head["mtp"] == 1, "worker identity")
    seen, seen_modules, reasons = set(), Counter(), Counter()
    projections = mixed = all_exact = 0
    for j in range(1, len(ranks[0])):
        items = [rows[j] for rows in ranks]
        first = items[0]
        build = j == 1
        check(all(r["event"] == ("build" if build else "trial") and r["spans"] == first["spans"]
                  and r["width"] == first["width"] and r["spec_requests"] == first["spec_requests"]
                  and set(r["checks"]) == set(MODULES) for r in items), "inconsistent rank layout")
        spans = first["spans"]
        check(spans and len({s["slot"] for s in spans}) == len(spans), "invalid packed slots")
        end = 0
        for span in spans:
            matches = [k for k, v in cases.items() if re.fullmatch(
                re.escape(v["response"])+r"-0(?:-[0-9a-fA-F]{8})?", span["rid"])]
            check(len(matches) == 1, "HTTP join")
            key = matches[0]
            check(key not in seen and cases[key]["prompt"] == span["prompt"] and
                  (key == "warmup-01" if build else key.startswith("request-")) and
                  0 <= span["slot"] < 32 and end <= span["packed"] <= first["width"]-256, "bad span "+key)
            end = span["packed"] + 256
            seen.add(key)
        if build:
            check(all(set(r["checks"].values()) == {"build"} for r in items), "publication")
            continue
        served = set(MODULES)
        for r in items:
            for module, status in r["checks"].items():
                check(status in ("served_exact", "frame_mismatch", "input_mismatch"), "unknown disposition")
                if status != "served_exact":
                    served.discard(module)
                    reasons[module+"."+status] += len(spans)
        for module in served:
            seen_modules[module] += len(spans)
        if served.intersection(MODULES[1:]):
            projections += len(spans)
            if first["spec_requests"] > 0:
                mixed += len(spans)
        if len(served) == 3:
            all_exact += len(spans)
    return dict(diagnostic_only=True, full_layer_skips=0, end_to_end_gain_claim=False,
                measured_trials=len(seen.intersection(KEYS[2:])), measured_projection_requests=projections,
                mixed_spec_projection_requests=mixed, all_three_exact_requests=all_exact,
                tp4_reused_rows={m: seen_modules[m]*256 for m in MODULES}, rank_request_rejections=dict(reasons))


def main():
    parser = ArgumentParser(description=__doc__)
    for name in ("trace", "client", "inputs"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--reference", type=Path)
    parser.add_argument("--source", type=Path, default=Path(__file__).with_name("q38_apc_mtp.py"))
    args = parser.parse_args()
    raw = args.inputs.read_bytes()
    check(sha(raw) == FROZEN, "wrong frozen prompts")
    packet = json.loads(raw)
    prompts = packet["warmup"] + packet["requests"]
    cases = read_client(args.client, prompts)
    traces = [[json.loads(s) for s in (args.trace/f"rank-{i}.jsonl").read_bytes().splitlines()] for i in range(4)]
    report = inspect(traces, cases, sha(args.source.read_bytes()), tokens(prompts[0][16128:16384]))
    if args.reference:
        original = read_client(args.reference, prompts)
        check({r["response"] for r in cases.values()}.isdisjoint(r["response"] for r in original.values()),
              "not independent client runs")
        diffs = {k: next(i for i, (x, y) in enumerate(zip(r["ids"], original[k]["ids"]), 1) if x != y)
                 for k, r in cases.items() if r["ids"] != original[k]["ids"]}
        report.update(exact_streams=34-len(diffs), first_differences=diffs)
    print(json.dumps(report, sort_keys=True))
    if not report["measured_projection_requests"]:
        raise SystemExit(3)
    if args.reference and diffs:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
