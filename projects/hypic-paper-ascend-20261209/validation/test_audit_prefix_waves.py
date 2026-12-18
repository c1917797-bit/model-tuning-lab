"""Build real client receipts with synthetic in-memory streams and a deterministic clock."""
from contextlib import contextmanager, redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import audit_prefix_waves as audit
import prefix_waves as client


class Fixture:
    def __init__(self, arm):
        self.arm = arm
        self.tick = 10**9 if arm == "A" else 5 * 10**8
        self.wave_number = 0

    def monotonic_ns(self):
        self.wave_number += 1
        return self.wave_number * 10 * self.tick

    def capture(self, port, body, barrier):
        index = json.loads(body)["prompt"][-1]
        barrier.wait()
        number = (self.wave_number - 1) // 4 + 1
        start = self.wave_number * 10 * self.tick
        short = index == 3 or (self.arm == "B" and number == 2 and index == 4)
        n = 1 if index < 2 else (800 if short else 1024)
        tokens = [19] * n
        if self.arm == "B" and index == 2:
            tokens[21] = 20  # identical text, different IDs
        choice = dict(index=0, text=" ", finish_reason="stop" if short else "length")
        if index != 9:
            choice["token_ids"] = tokens
        rid = f"response-{self.arm}-{number}-{index}"
        chunks = [
            b": comment\r\n\r\n",
            b"data: " + client.encode(dict(id=rid, choices=[dict(text="")])) + b"\n\n",
            b"data: " + client.encode(dict(id=rid, choices=[choice])) + b"\n\n",
            b"data: " + client.encode(dict(id=rid, choices=[], usage=dict(prompt_tokens=32768,
                              total_tokens=32768 + n, completion_tokens=n))) + b"\n\n",
            b"data: [DONE]\n\n",
        ]
        wire, ledger = b"", []
        for i, block in enumerate(chunks, 1):
            ledger.append(dict(start=len(wire), end=len(wire) + len(block), ns=start + self.tick * i))
            wire += block
        return wire, ledger, dict(status=200, error=None, submit_ns=start + 10, end_ns=start + self.tick * 6)


@contextmanager
def change(path, **updates):
    raw = path.read_bytes()
    obj = json.loads(raw)
    obj.update(updates)
    path.write_bytes(client.encode(obj))
    try:
        yield
    finally:
        path.write_bytes(raw)


class AuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.manifest = cls.root / "manifest.json"
        cls.manifest.write_bytes(client.encode(dict(prompts=[[0] * 32767 + [i] for i in range(42)])))
        cls.a, cls.b = cls.root / "A", cls.root / "B"
        for directory in (cls.a, cls.b):
            fake = Fixture(directory.name)
            with patch.object(client, "capture", fake.capture), patch.object(client, "time", fake), \
                    redirect_stderr(io.StringIO()), redirect_stdout(io.StringIO()):
                code = client.main(["--url", "http://127.0.0.1:8888", "--model", "qwen35",
                                    "--output", str(directory), "--manifest", str(cls.manifest)])
            if code:
                raise RuntimeError("fixture failed")
        cls.config, cls.tasks = audit.inputs(cls.manifest, json.loads((cls.a / "config.json").read_bytes()))
        cls.round1 = cls.a / "round-01"

    def verify_a(self):
        return audit.verify_run(self.a, self.config, self.tasks)

    def test_cli_three_rounds_pair_differences_and_repeatability(self):
        result = subprocess.run([sys.executable, "-B", audit.__file__, self.a, self.b, self.manifest],
                                check=True, capture_output=True, text=True)
        report = json.loads(result.stdout)
        self.assertEqual(report["scope"], "client_receipts_only")
        totals = report["measured_totals"]
        self.assertEqual(totals["requests"], 120)
        self.assertEqual(totals["matching_outputs"], 113)
        self.assertEqual(totals["matching_1024"], 110)
        self.assertEqual(totals["missing_ids"], 3)
        self.assertEqual(totals["matching_text"], 120)
        first, second, _ = report["pairs"]
        self.assertEqual(first["warmup"]["matching_outputs"], 2)
        self.assertEqual(first["A"]["short"], 1)
        self.assertEqual(second["B"]["short"], 2)
        self.assertEqual(first["A"]["wall_s"], 26)
        self.assertEqual(first["A"]["ttft_s"], 3)
        self.assertEqual(first["A"]["e2e_s"], 6)
        self.assertEqual(first["delta_pct"]["output_tokens_per_s"], 100)
        self.assertLess(second["delta_pct"]["output_tokens_per_s"], 100)
        for key in ("ttft_s", "tpot_s", "e2e_s", "wall_s"):
            self.assertAlmostEqual(report["delta_pct"][key]["median"], -50)
        diff = second["measured"]["differences"]
        self.assertEqual([x["index"] for x in diff], [2, 4])
        self.assertEqual(diff[0]["first_token_difference"], dict(position=22, left=19, right=20))
        self.assertEqual(diff[1]["first_token_difference"], dict(position=801, left=19, right=None))
        self.assertEqual(report["within_arm"]["A"][0]["measured"]["differences"], [])
        self.assertEqual(report["within_arm"]["B"][0]["measured"]["differences"][0]["index"], 4)

    def test_response_hashes_and_metrics(self):
        for key in ("prompt_sha256", "request_sha256", "events_sha256", "sse_sha256", "text_sha256",
                    "ttft_s", "tpot_s", "e2e_s", "token_ids", "short", "done_ns"):
            with self.subTest(key=key), change(self.round1 / "request-02.json", **{key: "altered"}):
                with self.assertRaisesRegex(ValueError, key):
                    self.verify_a()

    def test_wire_and_ledger_checked_before_trusting_reported_hashes(self):
        path = self.round1 / "request-02.events.jsonl"
        raw = path.read_bytes()
        for key in ("start", "end", "ns"):
            events = [json.loads(line) for line in raw.splitlines()]
            events[1][key] = 0
            revised = b"".join(client.encode(e) + b"\n" for e in events)
            path.write_bytes(revised)
            try:
                with change(self.round1 / "request-02.json", events_sha256=audit.digest(revised)):
                    with self.assertRaisesRegex(ValueError, "event"):
                        self.verify_a()
            finally:
                path.write_bytes(raw)
        path = self.round1 / "request-02.sse"
        raw = path.read_bytes()
        revised = raw.replace(b'"text":" "', b'"text":"X"')
        path.write_bytes(revised)
        try:
            with change(self.round1 / "request-02.json", sse_sha256=audit.digest(revised)):
                with self.assertRaisesRegex(ValueError, "text_sha256"):
                    self.verify_a()
        finally:
            path.write_bytes(raw)

    def test_shared_release_is_checked_even_if_request_metrics_are_correct(self):
        path = self.round1 / "summary.json"
        rows = json.loads(path.read_bytes())["requests"]
        row = rows[2]
        row["start_ns"] += 1
        row["ttft_s"] = (row["first_text_ns"] - row["start_ns"]) / 1e9
        row["e2e_s"] = (row["end_ns"] - row["start_ns"]) / 1e9
        with change(path, requests=rows), change(self.round1 / "request-02.json", **row):
            with self.assertRaisesRegex(ValueError, "barrier"):
                self.verify_a()

    def test_config_summary_and_totals(self):
        for path, key in ((self.a / "config.json", "manifest_sha256"),
                          (self.a / "config.json", "client_sha256"),
                          (self.a / "config.json", "rounds_requested"),
                          (self.round1 / "summary.json", "output_tokens_per_s"),
                          (self.round1 / "summary.json", "short"),
                          (self.a / "summary.json", "rounds"),
                          (self.a / "summary.json", "throughput_distribution")):
            with self.subTest(key=key), change(path, **{key: 0}):
                with self.assertRaisesRegex(ValueError, key):
                    self.verify_a()

    def test_same_directory_or_missing_round(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(audit.main(list(map(str, (self.a, self.a, self.manifest)))), 1)
        self.assertIn("distinct", json.loads(stdout.getvalue())["audit_error"])
        with change(self.a / "round-03" / "summary.json", requests=[]):
            with self.assertRaisesRegex(ValueError, "request count"):
                self.verify_a()


if __name__ == "__main__":
    unittest.main()
