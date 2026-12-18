"""Correctness diagnostic only. Never use these staggered arrivals for performance.

The observer infers an order from A's first nonempty SSE events. This is not a
server slot map. Replay passes only the original frozen prompts to request_case.
"""
import concurrent.futures
import hashlib
import json
from pathlib import Path
import re
import threading
import time

KEYS = ["warmup-00", "warmup-01"] + [f"request-{i:02}" for i in range(32)]
GAP_NS = 30_000_000


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _read(path):
    return json.loads(path.read_bytes())


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _case(client, key, prompt=None, compare=False):
    root = client/key
    body = (root/"request.json").read_bytes()
    receipt = _read(root/"receipt.json")
    req = json.loads(body)
    _check(len(req["prompt"]) == 32768 and (prompt is None or req["prompt"] == prompt)
           and receipt["request_sha256"] == _sha(body) and receipt["key"] == key
           and receipt["http_status"] == 200 and not receipt["error"]
           and receipt["finish_reasons"] == ["length"], "invalid receipt or prompt "+key)
    events = [e for e in receipt["events"] if e["token_ids"]]
    _check(events and receipt["submit_ns"] <= events[0]["received_ns"] <= receipt["done_ns"],
           "no valid first token "+key)
    row = dict(sha=_sha(body), first=events[0]["received_ns"],
               submit=receipt["submit_ns"], end=receipt["done_ns"])
    if compare:
        wire = (root/"response.sse").read_bytes()
        chunks = [s[5:].strip() for s in wire.splitlines() if s.startswith(b"data:")]
        _check(_sha(wire) == receipt["sse_sha256"] and chunks and chunks.pop() == b"[DONE]",
               "bad stream "+key)
        replies = [json.loads(c) for c in chunks]
        choices = [c for e in replies for c in e.get("choices", [])]
        packets = [c["token_ids"] for c in choices if c.get("token_ids")]
        ids = [t for packet in packets for t in packet]
        widths = list(map(len, packets))
        usage, = [e["usage"] for e in replies if e.get("usage") is not None]
        _check(receipt["response_id"] and all(e.get("id") in (None, receipt["response_id"])
               and "error" not in e for e in replies) and all(c["index"] == 0 for c in choices)
               and [c["finish_reason"] for c in choices if c.get("finish_reason")] == ["length"]
               and usage["prompt_tokens"] == 32768 and usage["completion_tokens"] == 512
               and ((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
               == (0 if key == "warmup-00" else 16128)
               and packets == [e["token_ids"] for e in events] and ids == receipt["output_token_ids"]
               and len(ids) == 512 and all(type(t) is int and t >= 0 for t in ids)
               and widths[0] == 1 and set(widths) <= {1, 2}, "invalid MTP1 packets "+key)
        row.update(ids=ids, widths=widths, response=receipt["response_id"])
    return row


def _rank(rows, field):
    group = rows[2:]
    _check(len(group) == 32 and len({r[field] for r in group}) == 32 and
           len({r["sha"] for r in group}) == 32, "ambiguous request order")
    return [r["sha"] for r in sorted(group, key=lambda x:x[field])]


class _Release:
    def __init__(self, barrier, deadline, plan):
        self.barrier, self.deadline, self.plan = barrier, deadline, plan
        self.condition = threading.Condition()

    def gate(self, digest):
        owner = self

        class Gate:
            def wait(self, timeout=None):
                index = owner.barrier.wait(timeout=timeout)
                with owner.condition:
                    sent = owner.plan["release_times_ns"]
                    limit = owner.deadline.remaining()
                    if timeout is not None:
                        limit = min(limit, timeout)
                    if not owner.condition.wait_for(
                            lambda: owner.plan["request_order_sha256"][len(sent)] == digest,
                            timeout=limit):
                        raise TimeoutError("ordered diagnostic release")
                    if sent:
                        target = sent[-1]+GAP_NS
                        while (remaining := target-time.monotonic_ns()) > 0:
                            if remaining/1e9 >= owner.deadline.remaining():
                                raise TimeoutError("ordered diagnostic deadline")
                            time.sleep(remaining/1e9)
                    if owner.deadline.remaining() <= 0:
                        raise TimeoutError("ordered diagnostic deadline")
                    sent.append(time.monotonic_ns())
                    owner.condition.notify_all()
                return index

        return Gate()


def collect_ordered(h, wire, base, rows, out, until, reference):
    """Same transport and summary as run_arm.collect, replacing the barrier only."""
    out, reference = Path(out), Path(reference)
    h.check(h.KEYS == KEYS and len(rows) == 34, "Q32 keys")
    deadline = wire.Deadline(until, 780)
    prior = [_case(reference, key, row) for key, row in zip(KEYS, rows)]
    plan = dict(diagnostic_only=True, formal_comparison=False, simultaneous=False,
                gap_ns=GAP_NS, request_order_sha256=_rank(prior, "first"), release_times_ns=[])
    out.mkdir(mode=0o700)
    summary = {"schema": "qwen38.c32.client-result/v1", "intent": "admission", "arm": out.parent.name,
               "diagnostic_only": True, "concurrency": 32, "warmups": [], "measured": [], "error": None}
    try:
        for i in range(2):
            s = wire.request_case(base, KEYS[i], h.ALIAS, rows[i], out, deadline)
            summary["warmups"].append(s)
            h.check(s["ok"], "warmup failed")
        with wire.Metrics(base, out, 1.0, deadline) as metrics:
            metrics.sample("before")

            def release():
                summary["release_ns"] = time.monotonic_ns()

            gate = threading.Barrier(33, action=release)
            ordered = _Release(gate, deadline, plan)
            with concurrent.futures.ThreadPoolExecutor(max_workers=32) as pool:
                jobs = [pool.submit(wire.request_case, base, KEYS[i], h.ALIAS, rows[i], out, deadline,
                                    ordered.gate(prior[i]["sha"])) for i in range(2, 34)]
                try:
                    metrics.start()
                    gate.wait(timeout=min(30, deadline.remaining()))
                    summary["measured"] = [job.result() for job in jobs]
                finally:
                    metrics.finish()
            metrics.sample("after")
        h.check(len(plan["release_times_ns"]) == 32 and all(s["ok"] for s in summary["measured"]),
                "one or more measured requests failed")
    except BaseException as exc:
        summary["error"] = type(exc).__name__
        raise
    finally:
        h.write(out/"CLIENT_RESULT.json", summary)
        h.write(out/"ORDER_PLAN.json", plan)


def _frames(client):
    logs = "\n".join((client.parent/f"server.{k}").read_text(errors="replace") for k in ("stdout", "stderr"))
    pattern = (r"Iteration\((\d+)\): (\d+) context requests, (\d+) context tokens, "
               r"(\d+) generation requests, (\d+) generation tokens")
    frames = [tuple(map(int, f)) for f in re.findall(pattern, logs)]
    left, k = 32*(32768-16128), len(frames)
    while k and left > 0:
        k -= 1
        left -= frames[k][2]
    _check(left == 0 and k > 0 and frames[k][3] == 0 and frames[k-1][2:4] == (0, 1)
           and sum(x[2] for x in frames[:k]) == 2*32768-16128
           and all(y[0] == x[0]+1 for x, y in zip(frames, frames[1:])), "bad iteration log")
    return [f[1:] for f in frames[k:]]


def _diff(x, y):
    return next((i for i, (a, b) in enumerate(zip(x, y), 1) if a != b),
                min(len(x), len(y))+1 if len(x) != len(y) else None)


def _closed(client):
    rows = [_case(client, key, compare=True) for key in KEYS]
    result = _read(client/"CLIENT_RESULT.json")
    _check(not result["error"] and len(result["warmups"]) == 2 and len(result["measured"]) == 32
           and result["concurrency"] == 32 and all(s["ok"] for s in result["warmups"]+result["measured"])
           and len({r["response"] for r in rows}) == 34 and rows[0]["end"] <= rows[1]["submit"]
           and rows[1]["end"] <= result["release_ns"] <= min(r["submit"] for r in rows[2:])
           and max(r["submit"] for r in rows[2:]) < min(r["end"] for r in rows[2:]),
           "bad Q32 client completion")
    return rows, result["release_ns"]


def verify_order(reference, client):
    """Post-stop, CPU only. Compare full per-request SSE sequences and engine totals."""
    reference, client = Path(reference), Path(client)
    _check(reference.resolve() != client.resolve(), "same client")
    a, _ = _closed(reference)
    b, start = _closed(client)
    _check([x["sha"] for x in a] == [x["sha"] for x in b], "request SHA drift")
    plan = _read(client/"ORDER_PLAN.json")
    desired, submitted, observed = _rank(a, "first"), _rank(b, "submit"), _rank(b, "first")
    releases = plan["release_times_ns"]
    by_digest = {r["sha"]:r["submit"] for r in b[2:]}
    _check(plan["request_order_sha256"] == desired and plan["gap_ns"] == GAP_NS
           and plan["diagnostic_only"] and not plan["formal_comparison"] and not plan["simultaneous"]
           and len(releases) == 32 and start <= releases[0]
           and all(y-x >= GAP_NS for x, y in zip(releases, releases[1:]))
           and all(t <= by_digest[d] for d, t in zip(desired, releases)), "invalid release record")
    f, g = _frames(reference), _frames(client)
    mismatches = []
    for key, x, y in zip(KEYS, a, b):
        token, packet = _diff(x["ids"], y["ids"]), _diff(x["widths"], y["widths"])
        if token or packet:
            mismatches.append(dict(key=key, request_sha256=x["sha"], first_token=token, first_packet=packet))
    streams = sum(x["ids"] == y["ids"] for x, y in zip(a, b))
    widths = sum(x["widths"] == y["widths"] for x, y in zip(a, b))
    proxy = desired == submitted == observed and widths == 34 and f == g
    return dict(diagnostic_only=True, formal_comparison=False, same_schedule_certified=False,
                request_order_sha256=desired, submitted_sha256=submitted, first_token_sha256_order=observed,
                submit_matches_requested=desired == submitted, same_first_token_order=desired == observed,
                geometry_equal=f == g, first_geometry_difference=_diff(f, g), steps=[len(f), len(g)],
                same_sse_widths=widths == 34, width_exact_streams=widths, exact_streams=streams,
                full_token_match=streams == 34, proxy_match=proxy,
                diagnostic_match=proxy and streams == 34, differences=mismatches)
