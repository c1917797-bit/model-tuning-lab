"""Host-only Q64 synthetic SSE, calibration and TP4 reader fixtures."""
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch
from urllib.request import Request

import ready114 as m
from test_fan21 import opener


def emit(path, value):
    with path.open("xb") as file:
        file.write((json.dumps(value)+"\n").encode())


def stream(index):
    chunks = [[index]]+[[index, index]]*255+[[index]]
    rows = [dict(id="synthetic-"+str(index), choices=[dict(token_ids=chunk, index=0)])
            for chunk in chunks]
    rows.append(dict(choices=[dict(index=0, finish_reason="length")],
                     usage=dict(prompt_tokens=65536, completion_tokens=512,
                                prompt_tokens_details=dict(cached_tokens=0))))
    return ("".join("data: "+json.dumps(row)+"\n\n" for row in rows)+"data: [DONE]\n\n").encode()


class Loopback(ThreadingHTTPServer):
    request_queue_size = 64


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_POST(self):
        body = self.rfile.read(int(self.headers["Content-Length"]))
        index = json.loads(body)["prompt"][0]
        self.server.arrivals.append((index, self.client_address[1], m.fc.sha(body)))
        if index >= 2:
            # A serialized client cannot complete the fixture.
            self.server.all_received.wait(timeout=20)
        raw = stream(index)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)


def request_case(base, key, alias, body, out, deadline, barrier=None):
    folder = out/key
    folder.mkdir()
    data = json.dumps(dict(prompt=body, model=alias)).encode()
    (folder/"request.json").write_bytes(data)
    req = Request(base+"/v1/completions", data=data, headers={"Content-Type": "application/json"})
    client = opener()
    if barrier is not None:
        barrier.wait(timeout=20)
    submit = time.monotonic_ns()
    with client.open(req, timeout=20) as reply:
        raw = reply.read()
        first = time.monotonic_ns()
    (folder/"response.sse").write_bytes(raw)
    events = [json.loads(line[5:]) for line in raw.splitlines() if line.startswith(b"data: {")]
    chunks = [event["choices"][0]["token_ids"] for event in events[:-1]]
    receipt = dict(submit_ns=submit, key=key, response_id=events[0]["id"], http_status=reply.status,
                   error=None, request_sha256=m.fc.sha(data), sse_sha256=m.fc.sha(raw),
                   events=[dict(token_ids=chunk, received_ns=first) for chunk in chunks],
                   output_token_ids=sum(chunks, []), done_ns=time.monotonic_ns())
    emit(folder/"receipt.json", receipt)
    return dict(ok=True, raw_pin=m.digest(folder/"receipt.json"))


def collect(trial, port, root):
    out = root/"client"
    out.mkdir()
    deadline = NS(remaining=lambda: 25)
    result = dict(arm="Aobs", diagnostic_only=True, concurrency=32, error=None)
    gate = threading.Barrier(33, action=lambda: result.update(release_ns=time.monotonic_ns()))

    def issue(i):
        return trial.wire.request_case(f"http://127.0.0.1:{port}", m.fc.KEYS[i], "fixture",
                                       trial.prompts[i], out, deadline, gate if i > 1 else None)

    result["warmups"] = [issue(0), issue(1)]
    with ThreadPoolExecutor(max_workers=32) as pool:
        jobs = [pool.submit(issue, i) for i in range(2, 34)]
        gate.wait(timeout=30)
        result["measured"] = [job.result() for job in jobs]
    emit(out/"CLIENT_RESULT.json", result)


class Tests(unittest.TestCase):
    def test_loopback_real_bytes_unchanged(self):
        cap = NS(LENGTH=65536, WIDTH=32, OUTPUT=512, collect=collect)
        original = NS(request_case=request_case, opener=opener)
        ctx = NS(wire=original, h=NS(KEYS=m.fc.KEYS), prompts=[[i]*65536 for i in range(34)],
                 length=65536, cap=cap)
        with TemporaryDirectory() as tmp, Loopback(("127.0.0.1", 0), Handler) as server:
            root = Path(tmp)/"Aobs"
            root.mkdir()
            port = server.server_address[1]
            emit(root/"ENTRY_PLAN.json", dict(arm="Aobs", diagnostic_only=True, formal_comparison=False,
                 simultaneous=True, free_admission=True, port=port, plugin_env={"Q38_OBSERVE_LENGTH": "65536"}))
            server.arrivals = []
            server.all_received = threading.Barrier(32)
            thread = threading.Thread(target=server.serve_forever)
            thread.start()
            try:
                # The actual yyp wire class is never imported on a developer host.
                with patch.object(m, "protocol"), patch.object(m.pump, "now", time.perf_counter_ns), \
                        patch.object(time, "monotonic_ns", time.perf_counter_ns), m.diagnostic(ctx) as trial:
                    self.assertIs(ctx.wire, original)
                    self.assertIsNot(trial.wire, original)
                    trial.cap.collect(trial, port, root)
            finally:
                server.shutdown()
                thread.join()
            self.assertIs(ctx.wire, original)
            self.assertEqual([x[0] for x in server.arrivals[:2]], [0, 1])
            self.assertEqual(len(server.arrivals), 34)
            pin = m.fc.sha("".join(x[2] for x in sorted(server.arrivals)).encode())
            with patch.dict(m.fc.INPUTS, {65536: ("fixture", pin, 0)}):
                rows, trace, info = m.transport(root)
                self.assertEqual(info["concurrent_connections"], 32)
                self.assertEqual([r["ids"] for r in rows], [[i]*512 for i in range(34)])
                result = m.read(root/"client/CLIENT_RESULT.json")
                for i, summary in enumerate(result["warmups"]+result["measured"]):
                    folder = root/"client"/m.fc.KEYS[i]
                    self.assertEqual(summary["raw_pin"], m.digest(folder/"receipt.json"))
                    self.assertEqual(stream(i), (folder/"response.sse").read_bytes())
                    if i >= 2:
                        self.assertLess(rows[i]["submit"], result["release_ns"])
                        self.assertGreater(trace[i-2]["first_write_ns"], result["release_ns"])
                for field in ("encoded_ns", "connect_ns", "first_write_ns", "request_sha256"):
                    bad = deepcopy(trace)
                    bad[0][field] = 0
                    with self.assertRaises(ValueError):
                        m.clocks(bad, result["release_ns"], rows, port)
                (root/"client/request-03/response.sse").write_bytes(b"broken")
                with self.assertRaises(ValueError):
                    m.transport(root)

    def test_no_formal_or_forced_admission(self):
        with TemporaryDirectory() as tmp:
            for role in ("native", "candidate", "Aobs"):
                root = Path(tmp)/role
                root.mkdir()
                emit(root/"ENTRY_PLAN.json", dict(arm=role, formal_comparison=role != "Aobs",
                     simultaneous=True, free_admission=False, diagnostic_only=True, plugin_env={}))
                with self.assertRaises(ValueError):
                    m.plan_for(root)

    def test_read_synthetic_four_rank_artifacts(self):
        import audit_observe as obs
        from test_probe23 import TestLaunch
        fixture = TestLaunch()
        fixture.setUp()
        self.addCleanup(fixture.doCleanups)
        (arm, _, _), owner, _ = fixture.observed("Aobs")
        root = owner/"Aobs"
        pin = m.digest(root/"site/tw_observe.py")
        # HTTP and clocks have a separate real-socket test. Here isolate
        # the historical four-rank binder and the projection grid.
        # test_launch22 uses a one-element stand-in for each prompt digest.
        original_read, original_hash = m.read, obs.token_hash

        def expanded(path):
            doc = original_read(path)
            if path.name == "request.json":
                doc["prompt"] *= 65536
            return doc

        with patch.object(m, "transport", return_value=(arm["rows"], [], {})), patch.object(m, "S38", pin), \
                patch.object(m, "read", expanded), \
                patch.object(obs, "token_hash", lambda x: original_hash(x[:1] if len(x) == 65536 else x)):
            side = m.reopen(root)
        self.assertEqual(side.layout, arm["layout"])
        self.assertEqual(side.events, arm["events"])
        self.assertEqual(len(side.proj), 408)
        out = m.report([side])
        self.assertEqual(out["arms"][0]["rank_count"], 4)
        self.assertFalse(out["formal"] or out["performance_credit"] or out["numerical_gate_passed"])
        self.assertNotRegex(json.dumps(out), r"synthetic-|[a-f0-9]{64}|token_ids")
        with self.assertRaisesRegex(ValueError, "independence"):
            m.report([side, side])


if __name__ == "__main__":
    unittest.main()
