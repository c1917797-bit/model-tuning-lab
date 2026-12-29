"""Exercise the actual HTTP client against a loopback fixture. No device claim."""
import io
import json
import sys
import threading
import unittest
from copy import deepcopy
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import switch_probe as sp


def sse(model="qwen", parts=("14 22 ", "26 38 46 58"), tokens=12, finish="stop"):
    def event(choices, **extra):
        return b"data: " + sp.encode(dict(model=model, choices=choices, **extra)) + b"\n\n"

    def delta(chunk, reason=None):
        return event([dict(index=0, delta={"content": chunk}, finish_reason=reason)])

    return (delta("") + b"".join(delta(part) for part in parts) + delta("", finish) +
            event([], usage=dict(prompt_tokens=42, completion_tokens=tokens)) +
            b"data: [DONE]\n\n")


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def send(self, body, mime, status=200):
        self.send_response(status)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        self.server.paths.append(self.path)
        if self.server.mode == "redirect":
            self.send_response(302)
            self.send_header("Location", "/elsewhere")
            self.end_headers()
            return
        drift = self.server.mode == "drift" and len(self.server.paths) > 1
        self.send(sp.encode({"data": [{"id": "qwen", "root": "b" if drift else "a"}]}),
                  "application/json")

    def do_POST(self):
        self.server.paths.append(self.path)
        self.server.body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        self.send(self.server.stream, "text/event-stream; charset=utf-8")


class SwitchProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = HTTPServer(("127.0.0.1", 0), Handler)
        cls.url = f"http://127.0.0.1:{cls.server.server_port}/v1"
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.server.paths = []
        self.server.mode = None
        self.server.stream = sse()

    def run_probe(self, **kwargs):
        report = sp.probe(self.url, "qwen", **kwargs)
        self.assertTrue(sp.validate_report(report))
        self.assertNotIn(sp.PROMPT, json.dumps(report))
        self.assertNotIn(sp.REFERENCE, json.dumps(report))
        self.assertFalse(report["npu_execution_proven"])
        return report

    def test_roundtrip(self):
        with patch.dict("os.environ", {"HTTP_PROXY": "http://127.0.0.1:1"}):
            report = self.run_probe(max_tokens=32, top_k=5)
        self.assertEqual(self.server.paths,
                         ["/v1/models"] + ["/v1/chat/completions"] * 4 + ["/v1/models"])
        self.assertEqual(self.server.body["max_tokens"], 32)
        self.assertEqual(self.server.body["top_k"], 5)
        self.assertEqual(report["status"], "ok")
        self.assertEqual(report["metrics"]["quality"], 1.)
        self.assertEqual(len(report["samples"]), 3)
        self.assertGreater(report["metrics"]["tpot_ms"], 0)
        self.assertEqual(report["metrics"]["ttft_ms"], max(r["ttft_ms"] for r in report["samples"]))
        self.assertAlmostEqual(report["metrics"]["throughput_tps"],
                               36000 / sum(r["e2e_ms"] for r in report["samples"]))

    def test_measures_first_content_not_empty_header(self):
        stream = io.BytesIO(sse(tokens=3))
        with patch.object(sp.time, "perf_counter", side_effect=range(1, 13)):
            sample = sp.stream_sample(stream, "qwen", 0, 30, 64)
        self.assertEqual(sample["ttft_ms"], 3000)
        self.assertEqual(sample["tpot_ms"], 1000)
        self.assertEqual(sample["e2e_ms"], 11000)

    def test_tampering(self):
        report = self.run_probe()
        for change in (lambda r: r["metrics"].update(quality=0),
                       lambda r: r["samples"].pop(),
                       lambda r: r["protocol"]["generation"].update(max_tokens=120),
                       lambda r: r["samples"][0].update(trimmed_sha256="a"*64),
                       lambda r: r["server"].update(after_sha256="a"*64),
                       lambda r: r.update(npu_execution_proven=True)):
            bad = deepcopy(report)
            change(bad)
            with self.assertRaises(ValueError):
                sp.validate_report(bad)

    def test_drift(self):
        self.server.mode = "drift"
        self.assertEqual(self.run_probe()["status"], "inconclusive")

    def test_mismatch_and_short_output(self):
        for parts in (("WRONG",), ()):
            self.server.stream = sse(parts=parts, tokens=1)
            report = self.run_probe()
            self.assertEqual(report["status"], "rejected")
            self.assertIsNone(report["warmup"]["tpot_ms"])
            self.assertEqual(report["samples"], [])
        self.server.stream = sse(parts=(sp.REFERENCE,))
        self.assertEqual(self.run_probe()["status"], "inconclusive")
        self.server.stream = sse(finish="length")
        self.assertEqual(self.run_probe()["status"], "rejected")

    def test_errors_redacted_and_fail_fast(self):
        for payload in (b"data: secret\n\n", sse()[:-14], sse(model="other"),
                        sse(tokens=65), b"data: " + b"a" * sp.LIMIT):
            self.server.stream = payload
            report = self.run_probe()
            self.assertEqual(report["status"], "failed")
            self.assertNotIn("secret", json.dumps(report))
        self.server.mode = "redirect"
        self.assertEqual(self.run_probe()["error"], "http_302")
        self.assertNotIn("/elsewhere", self.server.paths)
        with patch.object(sp, "request", side_effect=TimeoutError("secret")):
            self.assertEqual(self.run_probe()["error"], "timeout")

    def test_bad_arguments(self):
        for url in ("http://example.org:8080", "http://127.0.0.1:8080/evil",
                    "http://127.0.0.1:8080@host:80", "http://localhost:8000", "http://[::1]:0"):
            with self.assertRaises(ValueError):
                sp.probe(url, "qwen")
        for args in (dict(repeats=6), dict(timeout=0), dict(max_tokens=129), dict(top_k=False)):
            with self.assertRaises(ValueError):
                sp.probe(self.url, "qwen", **args)
        self.assertEqual(self.server.paths, [])