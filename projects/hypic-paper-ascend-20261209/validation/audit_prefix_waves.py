"""Audit two prefix_waves.py runs against the original manifest.

Usage: python3 -B audit_prefix_waves.py A B manifest.json
Exit 0 means the client receipts are internally consistent. See the JSON for
output differences, missing IDs and short generations. No worker, algorithm
qualification or task accuracy checks are performed here.
"""
import argparse
from hashlib import sha256
from io import BytesIO
from itertools import combinations, zip_longest
import json
from pathlib import Path
import re
from statistics import mean, median
import sys


LATENCIES = ("ttft_s", "tpot_s", "e2e_s")
METRICS = ("output_tokens_per_s", *LATENCIES, "wall_s")
GROUPS = ((0, 2), (2, 18), (18, 34), (34, 42))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(data):
    return sha256(data).hexdigest()


def compact(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def unique_object(items):
    result = dict(items)
    require(len(items) == len(result), "duplicate JSON key")
    return result


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_object)


def check(actual, expected, label):
    """Distinguish JSON booleans, integers, floats and nulls, including in arrays."""
    require(actual.keys() == expected.keys(), f"{label}: fields {actual.keys() ^ expected.keys()}")
    for key, value in expected.items():
        require(json.dumps(actual[key], sort_keys=True, allow_nan=False) ==
                json.dumps(value, sort_keys=True, allow_nan=False), f"{label}: {key} mismatch")


def inputs(manifest, config):
    raw = manifest.read_bytes()
    prompts = decode(raw)["prompts"]
    require(isinstance(prompts, list) and len(prompts) == 42, "expected 42 prompts")
    model = config["sampling"]["model"]
    require(isinstance(model, str) and model, "model alias")
    sampling = dict(model=model, temperature=0, seed=0, stream=True, stream_options={"include_usage": True})
    if "return_token_ids" in config["sampling"]:
        sampling["return_token_ids"] = True
    tasks = []
    for index, ids in enumerate(prompts):
        require(isinstance(ids, list) and len(ids) == 32768 and ids[:16384] == prompts[0][:16384]
                and all(type(i) is int and i >= 0 for i in ids), f"invalid prompt {index}")
        cap = 1 if index < 2 else 1024
        body = compact({**sampling, "prompt": ids, "max_tokens": cap})
        tasks.append(dict(index=index, max_tokens=cap, prompt_sha256=digest(compact(ids)),
                          request_sha256=digest(body)))
    client = config["client_sha256"]
    require(re.fullmatch("[a-f0-9]{64}", client), "invalid client digest")
    common = dict(manifest_sha256=digest(raw), prefix_sha256=digest(compact(prompts[0][:16384])),
                  sampling=sampling, wave_sizes=[2, 16, 16, 8], max_tokens=[1, 1024, 1024, 1024],
                  rounds_requested=3, client_sha256=client)
    return common, tasks


def framed_events(wire, ledger, submit, end):
    """Derive frame boundaries from bytes, independently of the event offsets."""
    records = iter(ledger.splitlines())
    stream = BytesIO(wire)
    start, prev = 0, submit
    fields = []
    for line in stream:
        if line.startswith(b"data:"):
            fields.append(line[5:].rstrip(b"\r\n").lstrip(b" "))
        elif line not in (b"\n", b"\r\n"):
            require(line.startswith((b":", b"event:", b"retry:", b"id:")), "unexpected SSE field")
        if line not in (b"\n", b"\r\n") and stream.tell() < len(wire):
            continue
        encoded = next(records, None)
        require(encoded is not None, "missing event")
        record = decode(encoded)
        ns = record["ns"]
        check(record, dict(start=start, end=stream.tell(), ns=ns), "event")
        require(type(ns) is int and prev <= ns <= end, "event outside response or out of order")
        if fields:
            yield ns, b"\n".join(fields)
        fields.clear()
        start, prev = stream.tell(), ns
    require(next(records, None) is None, "extra event")


def replay(root, task, wave):
    base = root / f"request-{task['index']:02d}"
    saved = decode(base.with_suffix(".json").read_bytes())
    require(saved["error"] is None, f"recorded failure: {saved['error']}")
    start, submit, end = (saved[k] for k in ("start_ns", "submit_ns", "end_ns"))
    require(all(type(v) is int for v in (start, submit, end)) and 0 <= start <= submit < end, "request clock")
    wire = base.with_suffix(".sse").read_bytes()
    events = base.with_suffix(".events.jsonl").read_bytes()
    first = done = ident = usage = finish = ids = None
    parts = []
    for stamp, payload in framed_events(wire, events, submit, end):
        require(done is None, "SSE data after [DONE]")
        if payload == b"[DONE]":
            done = stamp
            continue
        event = decode(payload)
        require(event.get("error") is None, "SSE error")
        if event.get("id") is not None:
            value = event["id"]
            require(isinstance(value, str) and value and ident in (None, value), "response identity")
            ident = value
        if event.get("usage") is not None:
            require(usage is None, "multiple usage totals")
            usage = event["usage"]
        for choice in event.get("choices", []):
            require(choice.get("index", 0) == 0 and finish is None, "invalid choice or choice after finish")
            value = choice.get("text", "")
            require(isinstance(value, str), "invalid SSE text")
            if value and first is None:
                first = stamp
            parts.append(value)
            if choice.get("token_ids") is not None:
                tokens = choice["token_ids"]
                require(isinstance(tokens, list) and all(type(i) is int and i >= 0 for i in tokens), "token IDs")
                if ids is None:
                    ids = []
                ids.extend(tokens)
            finish = choice.get("finish_reason")
    require(done is not None and finish in ("length", "stop"), "incomplete SSE")
    require(usage and usage["prompt_tokens"] == 32768, "prompt usage")
    n = usage["completion_tokens"]
    require(type(n) is int and 0 <= n <= task["max_tokens"], "output usage")
    require(ids is None or len(ids) == n, "ID count and usage disagree")
    if "total_tokens" in usage:
        require(usage["total_tokens"] == 32768 + n, "total usage")
    text = "".join(parts)
    row = dict(task, wave=wave, status=200, error=None, start_ns=start, submit_ns=submit, end_ns=end,
               sse_sha256=digest(wire), events_sha256=digest(events), first_text_ns=first, done_ns=done,
               response_id=ident, usage=usage, finish_reason=finish, output_tokens=n, token_ids=ids,
               short=n < task["max_tokens"], text_sha256=digest(text.encode()), e2e_s=(end - start) / 1e9,
               ttft_s=None if first is None else (first - start) / 1e9,
               tpot_s=None if first is None or n < 2 else (end - first) / 1e9 / (n - 1))
    check(saved, row, "request")
    return row


def stats(values):
    seq = sorted(v for v in values if v is not None)
    if not seq:
        return {"n": 0}
    count = len(seq)
    return dict(n=count, mean=mean(seq),
                **{f"p{p}": seq[(count * p - 1) // 100] for p in (50, 95, 99)})


def verify_run(root, config, tasks):
    actual = decode((root / "config.json").read_bytes())
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/?", actual["url"])
    require(match and 1 <= int(match[1]) <= 65535, f"{root}: endpoint")
    header = dict(config, url=actual["url"])
    check(actual, header, str(root / "config.json"))
    previous_end = 0
    runs, summaries = [], []
    seen = set()
    for number in (1, 2, 3):
        folder = root / f"round-{number:02d}"
        receipt = decode((folder / "summary.json").read_bytes())
        compact_rows = receipt.pop("requests")
        require(len(compact_rows) == 42, f"{folder}: request count")
        rows = []
        for wave, (left, right) in enumerate(GROUPS):
            for i in range(left, right):
                try:
                    row = replay(folder, tasks[i], wave)
                    check(compact_rows[i], {k: v for k, v in row.items() if k != "token_ids"}, "summary row")
                    ident = row["response_id"]
                    if ident is not None:
                        require(ident not in seen, "duplicate response ID")
                        seen.add(ident)
                except (ValueError, KeyError, TypeError, AttributeError) as exc:
                    raise ValueError(f"{folder}/request-{i:02d}: {exc}") from exc
                rows.append(row)
            starts = {row["start_ns"] for row in rows[left:right]}
            require(len(starts) == 1 and starts.pop() >= previous_end, f"{folder}: wave {wave} barrier")
            previous_end = max(row["end_ns"] for row in rows[left:right])
        batch = rows[2:]
        start = batch[0]["start_ns"]
        wall = (previous_end - start) / 1e9
        tokens = sum(r["output_tokens"] for r in batch)
        expected = dict(round=number, start_ns=start, end_ns=previous_end, wall_s=wall,
                        output_tokens=tokens, output_tokens_per_s=tokens / wall,
                        successful=40, errors=0, warmup_errors=0, short=sum(r["short"] for r in batch),
                        missing_token_ids=sum(r["token_ids"] is None for r in batch),
                        **{k: stats(r[k] for r in batch) for k in LATENCIES})
        check(receipt, expected, str(folder))
        summaries.append(expected)
        runs.append(rows)
    total = decode((root / "summary.json").read_bytes())
    rates = stats(s["output_tokens_per_s"] for s in summaries)
    check(total, dict(header, rounds=summaries, throughput_distribution=rates), str(root / "summary.json"))
    return runs, summaries


def compare(left, right):
    matched = matched_full = same_text = same_first = compared_first = unknown = 0
    differences = []
    for a, b in zip(left, right):
        x, y = a["token_ids"], b["token_ids"]
        same_text += a["text_sha256"] == b["text_sha256"]
        if x and y:
            compared_first += 1
            same_first += x[0] == y[0]
        change = {k: [a[k], b[k]] for k in ("output_tokens", "finish_reason", "text_sha256") if a[k] != b[k]}
        if x is None or y is None:
            unknown += 1
        elif x != y:
            pos = next(i for i, (u, v) in enumerate(zip_longest(x, y)) if u != v)
            change["first_token_difference"] = dict(position=pos + 1, left=x[pos] if pos < len(x) else None,
                                                    right=y[pos] if pos < len(y) else None)
        if change:
            differences.append(dict(index=a["index"], **change))
        elif x is not None and y is not None:
            matched += 1
            matched_full += len(x) == 1024
    return dict(requests=len(left), matching_outputs=matched, matching_1024=matched_full,
                matching_text=same_text, first_tokens_compared=compared_first, first_tokens_equal=same_first,
                missing_ids=unknown, differences=differences)


def describe(rows, summary):
    return dict(output_tokens=summary["output_tokens"], output_tokens_per_s=summary["output_tokens_per_s"],
                wall_s=summary["wall_s"], short=summary["short"],
                short_requests=[dict(index=r["index"], tokens=r["output_tokens"], reason=r["finish_reason"])
                                for r in rows[2:] if r["short"]],
                **{k: summary[k].get("mean") for k in LATENCIES},
                latency_samples={k: summary[k]["n"] for k in LATENCIES})


def audit(a, b, manifest):
    require(not a.samefile(b), "A and B must be distinct output directories")
    config, tasks = inputs(manifest, decode((a / "config.json").read_bytes()))
    runs_a, summaries_a = verify_run(a, config, tasks)
    runs_b, summaries_b = verify_run(b, config, tasks)
    pairs = []
    for i, (left, right) in enumerate(zip(runs_a, runs_b)):
        x, y = describe(left, summaries_a[i]), describe(right, summaries_b[i])
        changes = {key: (y[key] / x[key] - 1) * 100 if x[key] and y[key] is not None else None
                   for key in METRICS}
        pairs.append(dict(round=i + 1, A=x, B=y, delta_pct=changes,
                          measured=compare(left[2:], right[2:]), warmup=compare(left[:2], right[:2])))
    spread = {}
    for key in METRICS:
        values = [pair["delta_pct"][key] for pair in pairs]
        spread[key] = (dict(mean=mean(values), median=median(values), min=min(values), max=max(values))
                       if None not in values else None)
    repeat = {}
    for arm, runs in (("A", runs_a), ("B", runs_b)):
        repeat[arm] = [dict(rounds=[i + 1, j + 1], measured=compare(runs[i][2:], runs[j][2:]),
                            warmup=compare(runs[i][:2], runs[j][:2])) for i, j in combinations(range(3), 2)]
    totals = {k: sum(pair["measured"][k] for pair in pairs) for k in pairs[0]["measured"] if k != "differences"}
    return dict(scope="client_receipts_only", client_sha256=config["client_sha256"],
                manifest_sha256=config["manifest_sha256"], sampling=config["sampling"],
                delta_formula="(B/A - 1) * 100, arithmetic mean per latency, per round",
                request_index_base=0, token_position_base=1, measured_totals=totals, pairs=pairs,
                delta_pct=spread, within_arm=repeat)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("A", "B", "manifest"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args(argv)
    try:
        report = audit(args.A, args.B, args.manifest)
    except (OSError, ValueError, KeyError, TypeError, AttributeError, IndexError) as exc:
        print(json.dumps({"audit_error": str(exc)}))
        return 1
    print(json.dumps(report, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
