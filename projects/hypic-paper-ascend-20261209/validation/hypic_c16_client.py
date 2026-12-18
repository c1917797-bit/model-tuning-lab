"""0.30 loopback client for the archived v2p2 C16 rolling hot-document workload.

Use one fresh server per arm. Request construction is arm-independent. Cold
publication and prefix priming never enter the 40-request throughput window.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import re
from statistics import mean
import time
import urllib.request

CASES = "82b82a0bf20f1838735983bd5f43216daeb203f72f5288e6c9c0dba481182932"
DOC = "93ba1ffd678a3f620f843019138ae6b380d907ff5115f8fa020c1eee43bd5110"
CONCURRENCY = 16
OUTPUT = 1024


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def save(path, data):
    with path.open("xb") as file:
        file.write(data if isinstance(data, bytes) else canonical(data)+b"\n")


def workload(manifest):
    raw = Path(manifest).read_bytes()
    require(sha(raw) == CASES, "unexpected manifest")
    packet = json.loads(raw)
    cases = packet["cases"][1:]
    require(len(cases) == 40 and packet["native_shared_prefix_tokens"] == 3072,
            "historical request count and shared prefix")
    first = cases[0]["prompt_token_ids"]
    doc = first[3264:3264+16384]
    require(sha(canonical(doc)) == DOC, "unexpected document")
    # The historical screen appends one token to prime a full last prefix block.
    tasks = [("prefix", first[:3073], 1), ("warm", doc, 1)]
    for i, case in enumerate(cases, 1):
        ids, start = case["prompt_token_ids"], case["segment_start"]
        require(len(ids) == 32768 and ids[:3072] == first[:3072] and
                start == 3200 + 64*i and case["segment_length"] == 16384 and
                ids[start:start+16384] == doc, f"invalid placement {i}")
        tasks.append((f"case{i:02}", ids, OUTPUT))
    return tasks


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def request(url, out, task):
    label, tokens, count = task
    client = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    body = canonical(dict(model="qwen38-27b", prompt=tokens, temperature=0, seed=0, ignore_eos=True,
                          return_token_ids=True, min_tokens=count, max_tokens=count, stream=True,
                          stream_options={"include_usage": True}))
    save(out/(label+".request"), body)
    req = urllib.request.Request(url+"/v1/completions", data=body,
                                 headers={"Content-Type": "application/json", "Accept": "text/event-stream",
                                          "X-Request-Id": "hypic-c16-"+label})
    wire = bytearray()
    events, ids, usage, finish = [], [], [], []
    ident = first = last = done = None
    start = time.monotonic_ns()
    try:
        with client.open(req, timeout=900) as response:
            status = response.status
            for line in response:
                stamp = time.monotonic_ns()
                offset = len(wire)
                wire.extend(line)
                if not line.strip():
                    continue
                require(line.startswith(b"data:") and done is None, label+" malformed SSE")
                events.append([offset, stamp])
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    done = stamp
                    continue
                item = json.loads(payload)
                require(not item.get("error"), label+" server error")
                ident = ident or item["id"]
                require(item["id"] == ident, label+" response identity")
                if item.get("usage") is not None:
                    usage.append(item["usage"])
                for choice in item["choices"]:
                    require(choice["index"] == 0 and not finish, label+" choice")
                    part = choice.get("token_ids") or []
                    if part:
                        require(isinstance(part, list) and all(type(t) is int and t >= 0 for t in part),
                                label+" token IDs")
                        first = first or stamp
                        last = stamp
                        ids.extend(part)
                    if choice.get("finish_reason") is not None:
                        finish.append(choice["finish_reason"])
    finally:
        save(out/(label+".sse"), bytes(wire))
        save(out/(label+".events.json"), events)
    require(done and status == 200 and ident and len(usage) == 1 and len(ids) == count and
            finish == ["length"] and usage[0]["prompt_tokens"] == len(tokens) and
            usage[0]["completion_tokens"] == count and (count == 1 or last > first), label+" incomplete")
    row = dict(request_sha256=sha(body), response_id=ident, status=status,
               submit_ns=start, first_ns=first, last_ns=last, done_ns=done,
               usage=usage[0], output_token_ids=ids, sse_sha256=sha(wire), finish_reason="length")
    save(out/(label+".json"), row)
    print(label, count, "TTFT_ms", round((first-start)/1e6, 2), "E2E_s", round((done-start)/1e9, 3),
          "APC", (usage[0].get("prompt_tokens_details") or {}).get("cached_tokens"), flush=True)
    return row


def metrics(rows):
    require(len(rows) == 40 and len({r["response_id"] for r in rows}) == 40, "40 unique completions")
    events = sorted((r[k], delta) for r in rows for k, delta in (("submit_ns", 1), ("done_ns", -1)))
    active = peak = 0
    for _, delta in events:
        active += delta
        peak = max(active, peak)
    require(peak == CONCURRENCY and active == 0, "observed concurrency")
    wall = (events[-1][0]-events[0][0])/1e9
    seconds = sorted((r["done_ns"]-r["submit_ns"])/1e9 for r in rows)
    return dict(requests=len(rows), concurrency=peak, output_tokens=len(rows)*OUTPUT,
                wall_s=wall, output_tokens_per_second=len(rows)*OUTPUT/wall,
                mean_ttft_ms=mean((r["first_ns"]-r["submit_ns"])/1e6 for r in rows),
                mean_tpot_ms=mean((r["last_ns"]-r["first_ns"])/(OUTPUT-1)/1e6 for r in rows),
                mean_e2e_s=mean(seconds), p95_e2e_s=seconds[37])


def run(url, out, manifest):
    """Call only after service startup. The caller owns service and device cleanup."""
    require(re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", url), "loopback service required")
    out = Path(out).resolve(strict=True)
    tasks = workload(manifest)
    for task in tasks[:2]:
        request(url, out, task)
    # Same rolling client as archive/v2p2/async/run_vllm_hypic_activation.py.
    with ThreadPoolExecutor(max_workers=CONCURRENCY) as pool:
        rows = list(pool.map(lambda task: request(url, out, task), tasks[2:]))
    result = metrics(rows)
    save(out/"client_metrics.json", result)
    print(json.dumps(result), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url")
    parser.add_argument("out", type=Path)
    parser.add_argument("manifest", type=Path)
    run(**vars(parser.parse_args()))
