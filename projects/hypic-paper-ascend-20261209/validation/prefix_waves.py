"""Loopback /v1/completions benchmark for 42 fixed 32K prompts with a 16K prefix.

Each round reuses the same two warmups and three measured waves. Timestamps
are monotonic nanoseconds. An event record indexes bytes [start, end) in the
corresponding .sse file. The round wall clock includes gaps between waves.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPConnection, HTTPException
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys
import threading
import time


WAVES = (range(2), range(2, 18), range(18, 34), range(34, 42))
CAP = 1024
PROMPT = 32768
PREFIX = 16384


def encode(obj):
    return json.dumps(obj, separators=(",", ":"), allow_nan=False).encode()


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def save(path, data):
    with path.open("xb") as file:
        file.write(data if isinstance(data, bytes) else encode(data) + b"\n")


def valid_ids(ids):
    return isinstance(ids, list) and all(type(i) is int and i >= 0 for i in ids)


def prepare(manifest, model, return_token_ids):
    raw = manifest.read_bytes()
    prompts = json.loads(raw)["prompts"]
    if not isinstance(prompts, list) or len(prompts) != 42:
        raise ValueError("expected 42 prompts")
    params = dict(model=model, temperature=0, seed=0, stream=True, stream_options={"include_usage": True})
    if return_token_ids:
        params["return_token_ids"] = True
    tasks = []
    for index, ids in enumerate(prompts):
        if not valid_ids(ids) or len(ids) != PROMPT or ids[:PREFIX] != prompts[0][:PREFIX]:
            raise ValueError(f"prompt {index}: expected 32768 token IDs and shared 16384-token prefix")
        cap = 1 if index < 2 else CAP
        body = encode(dict(params, prompt=ids, max_tokens=cap))
        meta = dict(index=index, max_tokens=cap, prompt_sha256=digest(encode(ids)), request_sha256=digest(body))
        tasks.append((body, meta))
    config = dict(manifest_sha256=digest(raw), prefix_sha256=digest(encode(prompts[0][:PREFIX])),
                  sampling=params, wave_sizes=[len(w) for w in WAVES], max_tokens=[1, CAP, CAP, CAP])
    return config, tasks


def capture(port, body, barrier):
    """Keep JSON parsing and disk I/O outside the measured interval."""
    wire = bytearray()
    events = []
    status = error = None
    conn = HTTPConnection("127.0.0.1", port, timeout=900)
    barrier.wait()
    submit = time.monotonic_ns()
    try:
        conn.request("POST", "/v1/completions", body,
                     {"Content-Type": "application/json", "Accept": "text/event-stream"})
        with conn.getresponse() as response:
            status = response.status
            offset = 0
            for line in response:
                stamp = time.monotonic_ns()
                wire.extend(line)
                if line in (b"\n", b"\r\n"):
                    events.append(dict(start=offset, end=len(wire), ns=stamp))
                    offset = len(wire)
            if offset < len(wire):
                events.append(dict(start=offset, end=len(wire), ns=stamp))
    except (HTTPException, OSError) as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        end = time.monotonic_ns()
        conn.close()
    return bytes(wire), events, dict(status=status, submit_ns=submit, end_ns=end, error=error)


def parse(wire, events, row):
    """Retain partial output and the first fault even when a stream fails."""
    text, ids = [], []
    row.update(first_text_ns=None, done_ns=None, response_id=None, usage=None, finish_reason=None,
               output_tokens=None, token_ids=None, ttft_s=None, tpot_s=None, short=None)
    row["e2e_s"] = (row["end_ns"] - row["start_ns"]) / 1e9
    try:
        if row["status"] != 200:
            raise ValueError(f"HTTP {row['status']}")
        for event in events:
            block = wire[event["start"]:event["end"]]
            lines = [line[5:].lstrip(b" ") for line in block.splitlines() if line.startswith(b"data:")]
            if not lines:
                continue  # SSE comments and keepalives
            if row["done_ns"] is not None:
                raise ValueError("data after [DONE]")
            payload = b"\n".join(lines)
            if payload == b"[DONE]":
                row["done_ns"] = event["ns"]
                continue
            item = json.loads(payload)
            if item.get("error") is not None:
                raise ValueError(f"SSE error: {item['error']}")
            if item.get("id") is not None:
                if row["response_id"] not in (None, item["id"]):
                    raise ValueError("response ID changed")
                row["response_id"] = item["id"]
            if item.get("usage") is not None:
                row["usage"] = item["usage"]
            for choice in item.get("choices", []):
                if choice.get("index", 0) != 0 or row["finish_reason"] is not None:
                    raise ValueError("unexpected choice")
                part = choice.get("text", "")
                if not isinstance(part, str):
                    raise ValueError("invalid text")
                if part and row["first_text_ns"] is None:
                    row["first_text_ns"] = event["ns"]
                text.append(part)
                if choice.get("token_ids") is not None:
                    if not valid_ids(choice["token_ids"]):
                        raise ValueError("invalid output token IDs")
                    ids.extend(choice["token_ids"])
                    row["token_ids"] = ids
                row["finish_reason"] = choice.get("finish_reason")
        if row["done_ns"] is None or row["finish_reason"] not in ("length", "stop"):
            raise ValueError("missing [DONE] or invalid finish reason")
        usage = row["usage"] or {}
        if usage.get("prompt_tokens") != PROMPT:
            raise ValueError("missing or unexpected prompt_tokens")
        count = usage.get("completion_tokens")
        if type(count) is not int or not 0 <= count <= row["max_tokens"]:
            raise ValueError("missing or invalid completion_tokens")
        row["output_tokens"] = count
        row["short"] = count < row["max_tokens"]
        if row["token_ids"] is not None and len(ids) != count:
            raise ValueError("token ID count disagrees with usage")
    except (ValueError, KeyError, TypeError, AttributeError) as exc:
        row["error"] = row["error"] or str(exc)
    row["text_sha256"] = digest("".join(text).encode())
    first = row["first_text_ns"]
    if first is not None:
        row["ttft_s"] = (first - row["start_ns"]) / 1e9
        if row["output_tokens"] and row["output_tokens"] > 1:
            row["tpot_s"] = (row["end_ns"] - first) / 1e9 / (row["output_tokens"] - 1)


def distribution(values):
    values = sorted(x for x in values if x is not None)
    if not values:
        return {"n": 0}
    result = dict(n=len(values), mean=mean(values))
    for p in (50, 95, 99):
        result[f"p{p}"] = values[math.ceil(p * len(values) / 100) - 1]
    return result


def summarize(rows):
    measured = [row for row in rows if row["wave"]]
    success = [row for row in measured if row["error"] is None]
    start = min(row["start_ns"] for row in measured)
    end = max(row["end_ns"] for row in measured)
    wall = (end - start) / 1e9
    tokens = sum(row["output_tokens"] for row in success)
    return dict(start_ns=start, end_ns=end, wall_s=wall, output_tokens=tokens,
                output_tokens_per_s=tokens / wall if wall else None, successful=len(success),
                errors=len(measured) - len(success),
                warmup_errors=sum(row["error"] is not None for row in rows if not row["wave"]),
                short=sum(row["short"] for row in success),
                missing_token_ids=sum(row["token_ids"] is None for row in success),
                **{k: distribution(row[k] for row in success) for k in ("ttft_s", "tpot_s", "e2e_s")})


def run_round(pool, port, tasks, number, out):
    out.mkdir()
    captures = []
    for wave, indices in enumerate(WAVES):
        # The last arriving worker records the common release before any can issue a POST.
        release = []
        gate = threading.Barrier(len(indices), action=lambda: release.append(time.monotonic_ns()), timeout=60)
        futures = [pool.submit(capture, port, tasks[i][0], gate) for i in indices]
        for index, future in zip(indices, futures):
            wire, events, receipt = future.result()
            row = dict(tasks[index][1], **receipt, wave=wave, start_ns=release[0])
            captures.append((wire, events, row))
        print(f"round {number} wave {wave} received {len(indices)} responses", file=sys.stderr, flush=True)

    rows = []
    for wire, events, row in captures:
        name = f"request-{row['index']:02d}"
        event_bytes = b"".join(encode(event) + b"\n" for event in events)
        save(out / (name + ".sse"), wire)
        save(out / (name + ".events.jsonl"), event_bytes)
        row.update(sse_sha256=digest(wire), events_sha256=digest(event_bytes))
        parse(wire, events, row)
        save(out / (name + ".json"), row)
        rows.append(row)
    summary = dict(round=number, **summarize(rows))
    compact = [{k: v for k, v in row.items() if k != "token_ids"} for row in rows]
    save(out / "summary.json", dict(summary, requests=compact))
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--no-return-token-ids", action="store_true")
    args = parser.parse_args(argv)
    match = re.fullmatch(r"http://127\.0\.0\.1:([0-9]{1,5})/?", args.url)
    if not match or not 1 <= int(match[1]) <= 65535:
        parser.error("--url must be http://127.0.0.1:PORT")
    if args.rounds < 1:
        parser.error("--rounds must be positive")
    config, tasks = prepare(args.manifest, args.model, not args.no_return_token_ids)
    config.update(url=args.url, client_sha256=digest(Path(__file__).read_bytes()), rounds_requested=args.rounds)
    args.output.mkdir()
    save(args.output / "config.json", config)
    with ThreadPoolExecutor(max_workers=16) as pool:
        rounds = [run_round(pool, int(match[1]), tasks, n, args.output / f"round-{n:02d}")
                  for n in range(1, args.rounds + 1)]
    summary = dict(config, rounds=rounds,
                   throughput_distribution=distribution(r["output_tokens_per_s"] for r in rounds))
    save(args.output / "summary.json", summary)
    print(json.dumps(summary, allow_nan=False), flush=True)
    return int(any(r["errors"] or r["warmup_errors"] for r in rounds))


if __name__ == "__main__":
    sys.exit(main())
