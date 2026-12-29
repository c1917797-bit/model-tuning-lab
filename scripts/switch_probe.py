"""Low-load vLLM canary on an already approved local endpoint (stdlib only).

Screening evidence only. A supervisor must independently establish the physical
NPU binding, candidate activation, model/checkpoint and service ownership.
This client neither starts nor reconfigures a service. It never follows redirects.
"""
import argparse
import hashlib
import http.client
import json
import math
import re
import time
from copy import deepcopy
from datetime import datetime, timezone
from pathlib import Path


PROMPT = ("Double each number: 7 11 13 19 23 29. "
          "Reply only with the six results separated by single spaces.")
REFERENCE = "14 22 26 38 46 58"
GENERATION = {
    "stream": True, "stream_options": {"include_usage": True},
    "temperature": 0, "seed": 0, "ignore_eos": False,
    "chat_template_kwargs": {"enable_thinking": False},
}
LIMIT = 256 * 1024


def digest(data):
    return hashlib.sha256(data).hexdigest()


def source_sha256():
    return digest(Path(__file__).read_bytes().replace(b"\r\n", b"\n"))


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def utc():
    return datetime.now(timezone.utc).isoformat()


class ProbeError(Exception):
    """Fixed, redacted diagnostic, never a response body."""


def endpoint(base_url):
    match = re.fullmatch(r"http://(127\.0\.0\.1|\[::1\]):([0-9]{1,5})(?:/v1)?/?", base_url)
    if not match or not 1 <= int(match[2]) <= 65535:
        raise ValueError("use a literal loopback HTTP address with an explicit port")
    return match[1].strip("[]"), int(match[2])


def request(address, timeout, model, body=None):
    """One direct connection per request. No proxies, retries or redirects."""
    start = time.perf_counter()
    conn = http.client.HTTPConnection(*address, timeout=timeout)
    try:
        if body is None:
            conn.request("GET", "/v1/models")
        else:
            conn.request("POST", "/v1/chat/completions", body,
                         {"Content-Type": "application/json", "Accept": "text/event-stream"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise ProbeError(f"http_{response.status}")
            if body is None:
                raw = response.read(LIMIT + 1)
                if len(raw) > LIMIT:
                    raise ProbeError("oversized_model_list")
                cards = [c for c in json.loads(raw)["data"] if c.get("id") == model]
                if len(cards) != 1:
                    raise ProbeError("alias_missing_or_ambiguous")
                # vLLM generates timestamps/permission IDs on each listing.
                identity = {k: cards[0].get(k) for k in ("id", "root", "parent", "max_model_len")}
                return digest(encode(identity))
            if response.headers.get_content_type() != "text/event-stream":
                raise ProbeError("expected_sse")
            return stream_sample(response, model, start, timeout, json.loads(body)["max_tokens"])
    finally:
        conn.close()


def stream_sample(response, model, start, timeout, max_tokens):
    text = []
    first = last = finish = usage = None
    wire = hashlib.sha256()
    remaining = LIMIT
    while True:
        line = response.readline(remaining + 1)
        now = time.perf_counter()
        if now - start > timeout:
            raise TimeoutError
        remaining -= len(line)
        if remaining < 0:
            raise ProbeError("oversized_stream")
        if not line:
            raise ProbeError("missing_done")
        wire.update(line)
        if not line.strip() or line.startswith(b":"):
            continue
        if not line.startswith(b"data:"):
            raise ProbeError("unexpected_sse_field")
        data = line[5:].strip()
        if data == b"[DONE]":
            break
        event = json.loads(data)
        if "error" in event or event.get("model") != model:
            raise ProbeError("stream_error_or_alias_changed")
        if event.get("usage") is not None:
            usage = event["usage"]
        choices = event["choices"]
        if not choices:
            continue
        if finish is not None or len(choices) != 1 or choices[0]["index"] != 0:
            raise ProbeError("unexpected_choice")
        delta = choices[0]["delta"]
        if any(delta.get(k) for k in ("reasoning", "reasoning_content", "tool_calls")):
            raise ProbeError("unexpected_output_mode")
        chunk = delta.get("content")
        if chunk:
            if not isinstance(chunk, str):
                raise ProbeError("invalid_delta")
            if first is None:
                first = now
            last = now
            text.append(chunk)
        finish = choices[0].get("finish_reason")
    if finish not in ("stop", "length"):
        raise ProbeError("missing_or_invalid_finish")
    if not isinstance(usage, dict):
        raise ProbeError("missing_usage")
    tokens, inputs = usage["completion_tokens"], usage["prompt_tokens"]
    if (type(tokens) is not int or not 1 <= tokens <= max_tokens
            or type(inputs) is not int or inputs < 1):
        raise ProbeError("invalid_token_counts")
    answer = "".join(text)
    # First/last visible content timestamps are client-side estimates. One
    # buffered chunk or one output token cannot measure an inter-token interval.
    tpot = None
    if len(text) > 1 and tokens > 1 and last > first:
        tpot = 1000 * (last - first) / (tokens - 1)
    return {
        "ttft_ms": None if first is None else 1000 * (first - start),
        "tpot_ms": tpot, "e2e_ms": 1000 * (now - start),
        "completion_tokens": tokens, "prompt_tokens": inputs, "content_chunks": len(text),
        "finish_reason": finish, "correct": finish == "stop" and answer.strip() == REFERENCE,
        "answer_sha256": digest(answer.encode()), "stream_sha256": wire.hexdigest(),
        "trimmed_sha256": digest(answer.strip().encode()),
    }


def summarize(rows):
    def p95(key):
        if not rows or any(row[key] is None for row in rows):
            return None
        return sorted(row[key] for row in rows)[math.ceil(.95 * len(rows)) - 1]

    elapsed = sum(row["e2e_ms"] for row in rows)
    return {
        "ttft_ms": p95("ttft_ms"), "tpot_ms": p95("tpot_ms"),
        "throughput_tps": (1000 * sum(row["completion_tokens"] for row in rows) / elapsed
                           if elapsed else None),
        "quality": sum(row["correct"] for row in rows) / len(rows) if rows else None,
    }


def request_body(model, generation):
    return encode({**generation, "model": model, "messages": [{"role": "user", "content": PROMPT}]})


def protocol_for(model, *, repeats=3, timeout=30, max_tokens=64, top_k=-1):
    if (type(repeats) is not int or not 1 <= repeats <= 5 or
            type(timeout) not in (int, float) or not 0 < timeout <= 120):
        raise ValueError("require 1..5 repetitions and timeout in (0, 120] seconds")
    if type(max_tokens) is not int or not 1 <= max_tokens <= 128:
        raise ValueError("invalid max_tokens")
    if type(top_k) is not int or not (top_k == -1 or 1 <= top_k <= 128):
        raise ValueError("invalid top_k")
    if not re.fullmatch(r"[a-zA-Z0-9_./:+-]{1,256}", model):
        raise ValueError("invalid served model ID")
    generation = {**deepcopy(GENERATION), "max_tokens": max_tokens, "top_k": top_k}
    return {
        "endpoint": "/v1/chat/completions", "concurrency": 1, "warmups": 1,
        "repeats": repeats, "timeout_s": float(timeout), "retries": 0,
        "generation": generation, "workload": "repeated-identical-double-six-v1",
        "request_sha256": digest(request_body(model, generation)),
        "reference_sha256": digest(REFERENCE.encode()),
        "timing": "p95 nearest rank, first to last visible chunk/(completion tokens-1)",
        "throughput": "completion tokens / total client seconds through DONE",
        "quality": "stripped exact reference, natural stop, canary only",
    }


def stop_reason(warmup, row):
    if not row["correct"]:
        return "rejected", "canary_mismatch"
    if row["tpot_ms"] is None:
        return "inconclusive", "insufficient_token_intervals"
    if any(row[k] != warmup[k] for k in ("prompt_tokens", "completion_tokens", "answer_sha256")):
        return "inconclusive", "nondeterministic_output_or_tokenization"
    return None


def probe(base_url, model, *, repeats=3, timeout=30, max_tokens=64, top_k=-1):
    address = endpoint(base_url)
    protocol = protocol_for(model, repeats=repeats, timeout=timeout,
                            max_tokens=max_tokens, top_k=top_k)
    body = request_body(model, protocol["generation"])
    rows = []
    report = {
        "schema": "switch-probe/v1", "started_at": utc(), "model": model,
        "probe_sha256": source_sha256(), "protocol": protocol,
        "protocol_sha256": digest(encode(protocol)), "server": {"base_url": base_url},
        "warmup": None, "samples": rows, "status": "inconclusive", "error": None,
        "deployment_permitted": False, "npu_execution_proven": False,
    }
    try:
        before = request(address, timeout, model)
        report["server"]["before_sha256"] = before
        for index in range(repeats + 1):
            row = request(address, timeout, model, body)
            if index:
                rows.append(row)
            else:
                report["warmup"] = row
            reason = stop_reason(report["warmup"], row)
            if reason:
                report["status"], report["error"] = reason
                break
        else:
            report["status"] = "ok"
        after = request(address, timeout, model)
        report["server"]["after_sha256"] = after
        if before != after:
            report.update(status="inconclusive", error="service_identity_drift")
    except ProbeError as exc:
        report.update(status="failed", error=str(exc))
    except TimeoutError:
        report.update(status="failed", error="timeout")
    except (OSError, http.client.HTTPException, ValueError, TypeError, KeyError,
            AttributeError, IndexError, RecursionError):
        report.update(status="failed", error="transport_or_invalid_response")
    report.update(finished_at=utc(), metrics=summarize(rows))
    return report


def validate_report(report):
    """Recompute a receipt's summary and status. Transport provenance is external."""
    def check(ok):
        if not ok:
            raise ValueError("invalid switch probe receipt")

    def sha(value):
        check(re.fullmatch(r"[a-f0-9]{64}", value))

    try:
        check(report["schema"] == "switch-probe/v1" and report["probe_sha256"] == source_sha256())
        check(report["deployment_permitted"] is False and report["npu_execution_proven"] is False)
        params = report["protocol"]
        gen = params["generation"]
        expected = protocol_for(report["model"], repeats=params["repeats"],
                                timeout=params["timeout_s"], max_tokens=gen["max_tokens"],
                                top_k=gen["top_k"])
        check(encode(expected) == encode(params))
        check(digest(encode(params)) == report["protocol_sha256"])
        check(datetime.fromisoformat(report["started_at"]) <=
              datetime.fromisoformat(report["finished_at"]))
        server = report["server"]
        endpoint(server["base_url"])
        samples, warmup = report["samples"], report["warmup"]
        check(isinstance(samples, list) and len(samples) <= params["repeats"])
        check(not samples or warmup is not None)
        reason = None
        for row in ([warmup] if warmup is not None else []) + samples:
            check(reason is None)
            for name in ("stream_sha256", "answer_sha256", "trimmed_sha256"):
                sha(row[name])
            for name in ("prompt_tokens", "completion_tokens", "content_chunks"):
                check(type(row[name]) is int and row[name] >= 0)
            check(row["prompt_tokens"] > 0 and 1 <= row["completion_tokens"] <= gen["max_tokens"])
            check(row["finish_reason"] in ("stop", "length"))
            correct = row["finish_reason"] == "stop" and row["trimmed_sha256"] == params["reference_sha256"]
            check(row["correct"] is correct)
            check(0 < row["e2e_ms"] <= params["timeout_s"] * 1000)
            if row["content_chunks"]:
                check(0 < row["ttft_ms"] <= row["e2e_ms"])
            else:
                check(row["ttft_ms"] is None and not correct)
            if row["tpot_ms"] is not None:
                check(row["content_chunks"] > 1 and row["completion_tokens"] > 1)
                check(0 < row["tpot_ms"] * (row["completion_tokens"]-1)
                      <= row["e2e_ms"] - row["ttft_ms"] + 1e-6)
            reason = stop_reason(warmup, row)
        check(encode(report["metrics"]) == encode(summarize(samples)))
        if report["status"] == "failed":
            check(isinstance(report["error"], str) and report["error"])
        else:
            sha(server["before_sha256"])
            sha(server["after_sha256"])
            check(reason is not None or len(samples) == params["repeats"])
            if server["before_sha256"] != server["after_sha256"]:
                reason = "inconclusive", "service_identity_drift"
            check((report["status"], report["error"]) == (reason or ("ok", None)))
    except (TypeError, KeyError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError("malformed switch probe receipt") from exc
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--top-k", type=int, default=-1)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("xb") as target:
        result = probe(args.base_url, args.model, repeats=args.repeats, timeout=args.timeout,
                       max_tokens=args.max_tokens, top_k=args.top_k)
        target.write(encode(result) + b"\n")
    print(json.dumps({k: result[k] for k in ("status", "error", "metrics")}))
    raise SystemExit(0 if result["status"] == "ok" else 1)
