"""Offline checks for prefix_waves.py. No socket, dataset, model, or NPU required."""
from contextlib import redirect_stderr, redirect_stdout
import hashlib
import io
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import prefix_waves as client


def stream(count, *, ids=True, done=True):
    first = {"text": ""}
    last = {"text": "好", "finish_reason": "stop" if count < 1024 else "length"}
    if ids:
        first["token_ids"] = [5]
        last["token_ids"] = [12] * (count - 1)
    events = [
        {"choices": [first]},
        {"choices": [{"text": "你"}]},
        {"choices": [last]},
        {"choices": [], "usage": {"prompt_tokens": 32768, "completion_tokens": count}},
    ]
    blocks = [b"data: " + json.dumps(e).encode() + b"\r\n\r\n" for e in events]
    if done:
        blocks.append(b"data: [DONE]\n\n")
    return blocks


def parse(blocks):
    wire = b""
    events = []
    for i, block in enumerate(blocks, 1):
        events.append({"start": len(wire), "end": len(wire) + len(block), "ns": i * 10**9})
        wire += block
    row = dict(status=200, error=None, start_ns=0, end_ns=8 * 10**9, max_tokens=1024)
    client.parse(wire, events, row)
    return row


class StreamTest(unittest.TestCase):
    def test_timing_uses_first_nonempty_text_and_complete_end(self):
        row = parse(stream(3))
        self.assertIsNone(row["error"])
        self.assertEqual(row["ttft_s"], 2)
        self.assertEqual(row["e2e_s"], 8)
        self.assertEqual(row["tpot_s"], 3)
        self.assertTrue(row["short"])
        self.assertEqual(row["token_ids"], [5, 12, 12])
        self.assertEqual(row["text_sha256"], hashlib.sha256("你好".encode()).hexdigest())

    def test_one_token_without_ids(self):
        row = parse(stream(1, ids=False))
        self.assertIsNone(row["error"])
        self.assertIsNone(row["token_ids"])
        self.assertIsNone(row["tpot_s"])
        self.assertEqual(row["output_tokens"], 1)

    def test_incomplete_and_inconsistent_streams(self):
        cut = parse(stream(3, done=False))
        self.assertIn("[DONE]", cut["error"])
        self.assertEqual(cut["token_ids"], [5, 12, 12])
        self.assertEqual(cut["usage"]["completion_tokens"], 3)
        blocks = stream(3)
        blocks[3] = stream(4)[3]
        self.assertIn("disagrees", parse(blocks)["error"])
        self.assertIn("fault", parse([b'data: {"error":"fault"}\n\n'])["error"])
        self.assertIsNotNone(parse([b'data: invalid\n\n'])["error"])

    def test_timeout_keeps_partial_bytes(self):
        class Broken(io.BytesIO):
            status = 200

            def __iter__(self):
                yield from stream(3, done=False)[0].splitlines(keepends=True)
                raise TimeoutError("interrupted")

        with patch.object(client, "HTTPConnection") as factory:
            factory.return_value.getresponse.return_value = Broken()
            wire, events, row = client.capture(10000, b"{}", threading.Barrier(1))
        self.assertIn("TimeoutError", row["error"])
        self.assertEqual(wire, stream(3)[0])
        self.assertEqual(events[0]["end"], len(wire))


class WorkloadTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.manifest = Path(tmp.name) / "manifest.json"
        self.out = Path(tmp.name) / "output"
        self.args = ["--url", "http://127.0.0.1:10001", "--model", "qwen35",
                     "--manifest", str(self.manifest), "--output", str(self.out)]

    def prompts(self):
        return [[0] * 32767 + [i] for i in range(42)]

    def manifest_with(self, rows):
        self.manifest.write_bytes(client.encode({"prompts": rows}))

    def test_bad_manifest_or_url_cannot_send(self):
        with patch.object(client, "HTTPConnection") as factory, redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                client.main(self.args + ["--url", "http://example.org:80"])
            rows = self.prompts()
            rows[41][16383] = 8
            self.manifest_with(rows)
            with self.assertRaisesRegex(ValueError, "prompt 41"):
                client.main(self.args)
            rows[41][16383] = 0
            rows[0][-1] = True
            self.manifest_with(rows)
            with self.assertRaisesRegex(ValueError, "prompt 0"):
                client.main(self.args)
            factory.assert_not_called()
            self.assertFalse(self.out.exists())

    def test_three_rounds_barriers_raw_evidence_and_no_overwrite(self):
        self.manifest_with(self.prompts())
        widths = [2, 16, 16, 8]
        gates = [threading.Barrier(width, timeout=10) for width in widths]
        order = []

        class Connection:
            def __init__(self, host, port, timeout):
                self.target = host, port

            def request(self, method, path, body, headers):
                data = json.loads(body)
                index = data.pop("prompt")[-1]
                self.index = index
                order.append((index, data, method, path, self.target))
                gates[0 if index < 2 else 1 + (index - 2) // 16].wait()

            def getresponse(self):
                count = 1 if self.index < 2 else (1024 if self.index == 2 else 3)
                response = io.BytesIO(b"".join(stream(count)))
                response.status = 200
                return response

            def close(self):
                pass

        stdout = io.StringIO()
        with patch.object(client, "HTTPConnection", Connection), redirect_stdout(stdout), redirect_stderr(io.StringIO()):
            self.assertEqual(client.main(self.args + ["--rounds", "3"]), 0)
            with self.assertRaises(FileExistsError):
                client.main(self.args)
        summary = json.loads((self.out / "summary.json").read_bytes())
        self.assertEqual(summary, json.loads(stdout.getvalue()))
        self.assertEqual(len(summary["rounds"]), 3)
        self.assertEqual(len(order), 126)
        for i, params, method, path, target in order:
            self.assertEqual((method, path, target), ("POST", "/v1/completions", ("127.0.0.1", 10001)))
            self.assertEqual(params, dict(model="qwen35", max_tokens=1 if i < 2 else 1024,
                                          temperature=0, seed=0, stream=True, return_token_ids=True,
                                          stream_options={"include_usage": True}))
        for n in range(1, 4):
            root = self.out / f"round-{n:02d}"
            r = json.loads((root / "summary.json").read_bytes())
            self.assertEqual(r["successful"], 40)
            self.assertEqual(r["short"], 39)
            self.assertEqual(r["output_tokens"], 1024 + 39 * 3)
            self.assertEqual(r["output_tokens_per_s"], r["output_tokens"] / r["wall_s"])
            self.assertEqual(r["tpot_s"]["n"], 40)
            rows = r["requests"]
            self.assertEqual(r["start_ns"], rows[2]["start_ns"])
            self.assertEqual(r["end_ns"], max(row["end_ns"] for row in rows))
            pos = 0
            previous_end = 0
            for wave, width in enumerate(widths):
                group = rows[pos:pos + width]
                self.assertEqual({row["wave"] for row in group}, {wave})
                self.assertEqual(len({row["start_ns"] for row in group}), 1)
                self.assertGreaterEqual(group[0]["start_ns"], previous_end)
                previous_end = max(row["end_ns"] for row in group)
                start = 42 * (n - 1) + pos
                self.assertEqual(sorted(x[0] for x in order[start:start + width]), list(range(pos, pos + width)))
                pos += width
            raw = (root / "request-03.sse").read_bytes()
            events = (root / "request-03.events.jsonl").read_bytes()
            info = json.loads((root / "request-03.json").read_bytes())
            self.assertEqual(raw, b"".join(stream(3)))
            self.assertEqual(info["sse_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(info["events_sha256"], hashlib.sha256(events).hexdigest())
            timeline = [json.loads(line) for line in events.splitlines()]
            self.assertEqual([raw[e["start"]:e["end"]] for e in timeline], stream(3))
            self.assertEqual(timeline[1]["ns"], info["first_text_ns"])

    def test_failed_requests_preserved_and_excluded_from_numerator(self):
        self.manifest_with(self.prompts())

        def response():
            error = io.BytesIO(b'{"error":"unavailable"}')
            error.status = 503
            return error

        with patch.object(client, "HTTPConnection") as factory, redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            factory.return_value.getresponse.side_effect = response
            self.assertEqual(client.main(self.args + ["--rounds", "1", "--no-return-token-ids"]), 1)
            self.assertNotIn("return_token_ids", json.loads(factory.return_value.request.call_args.args[2]))
        root = self.out / "round-01"
        r = json.loads((root / "summary.json").read_bytes())
        self.assertEqual((r["warmup_errors"], r["errors"], r["output_tokens"]), (2, 40, 0))
        self.assertEqual(r["requests"][2]["error"], "HTTP 503")
        self.assertEqual((root / "request-02.sse").read_bytes(), b'{"error":"unavailable"}')


if __name__ == "__main__":
    unittest.main()
