"""Replay deterministic fixed-length streams through the client and independent audit."""

from contextlib import redirect_stderr, redirect_stdout
from hashlib import sha256
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import audit_fixed_prefix_waves as audit
import fixed_prefix_waves as fixed
import prefix_waves as base


class Streams:
    def __init__(self, tick, short=None):
        self.tick = tick
        self.short = short
        self.wave = 0
        self.sent = []

    def monotonic_ns(self):
        self.wave += 1
        return self.wave * 10 * self.tick

    def capture(self, port, body, barrier):
        params = json.loads(body)
        index = params.pop("prompt")[-1]
        barrier.wait()
        start = self.wave * 10 * self.tick
        self.sent.append((self.wave, index, params, sha256(body).hexdigest()))
        n = 1 if index < 2 else 1024
        if index == self.short:
            n -= 1
        choice = dict(index=0, text="x" if n else "", token_ids=[17] * n,
                      finish_reason="stop" if index == self.short else "length")
        usage = dict(prompt_tokens=32768, completion_tokens=n, total_tokens=32768 + n)
        payload = dict(id=f"response-{self.wave}-{index}", choices=[choice], usage=usage)
        data = b"data: " + json.dumps(payload).encode() + b"\n\n"
        wire = data + b"data: [DONE]\n\n"
        events = [dict(start=0, end=len(data), ns=start + self.tick),
                  dict(start=len(data), end=len(wire), ns=start + 2 * self.tick)]
        return wire, events, dict(status=200, error=None, submit_ns=start + 1,
                                  end_ns=start + 5 * self.tick)


class FixedWavesTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.manifest = cls.root / "manifest.json"
        cls.manifest.write_text(json.dumps({"prompts": [[0] * 32767 + [i] for i in range(42)]}))
        cls.a, cls.b = cls.root / "A", cls.root / "B"
        cls.sent = {}
        for directory, tick in ((cls.a, 10**9), (cls.b, 5 * 10**8)):
            streams = Streams(tick)
            if cls.run_client(directory, streams):
                raise RuntimeError("fixed client failed on complete synthetic output")
            cls.sent[directory] = streams.sent

    @classmethod
    def run_client(cls, directory, streams):
        with patch.object(base, "capture", streams.capture), patch.object(base, "time", streams), \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            return fixed.main(["--url", "http://127.0.0.1:8888", "--model", "qwen38",
                               "--manifest", str(cls.manifest), "--output", str(directory), "--rounds", "3"])

    def test_sent_bodies_config_and_receipts(self):
        for directory, sent in self.sent.items():
            config = json.loads((directory / "config.json").read_bytes())
            self.assertEqual(config["wave_sizes"], [2, 16, 16, 8])
            self.assertEqual(config["min_tokens"], [1, 1024, 1024, 1024])
            self.assertEqual(config["min_tokens"], config["max_tokens"])
            self.assertIs(config["sampling"]["ignore_eos"], True)
            self.assertEqual(config["client_sha256"], sha256(Path(fixed.__file__).read_bytes()).hexdigest())
            self.assertEqual(config["base_client_sha256"], sha256(Path(base.__file__).read_bytes()).hexdigest())
            self.assertEqual(len(sent), 126)
            for number in range(3):
                for wave, (left, right) in enumerate(((0, 2), (2, 18), (18, 34), (34, 42))):
                    indices = sorted(i for w, i, _, _ in sent if w == 4 * number + wave + 1)
                    self.assertEqual(indices, list(range(left, right)))
            for wave, index, params, digest in sent:
                n = 1 if index < 2 else 1024
                self.assertEqual(params, dict(model="qwen38", seed=0, temperature=0, stream=True,
                                              stream_options={"include_usage": True}, return_token_ids=True,
                                              max_tokens=n, min_tokens=n, ignore_eos=True))
                folder = directory / f"round-{1 + (wave - 1) // 4:02d}"
                row = json.loads((folder / f"request-{index:02d}.json").read_bytes())
                self.assertEqual(row["request_sha256"], digest)
                self.assertEqual((row["min_tokens"], row["max_tokens"]), (n, n))
                self.assertEqual(row["output_tokens"], n)

    def test_independent_replay_counts_only_measured_outputs(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            self.assertEqual(audit.main(list(map(str, (self.a, self.b, self.manifest)))), 0)
        report = json.loads(buf.getvalue())
        self.assertEqual(report["measured_totals"]["requests"], 120)
        self.assertEqual(len(report["pairs"]), 3)
        for pair in report["pairs"]:
            self.assertEqual(pair["A"]["output_tokens"], 40960)
            self.assertEqual(pair["A"]["wall_s"], 25)
            self.assertEqual(pair["B"]["output_tokens_per_s"], 40960 / 12.5)
        self.assertEqual(report["delta_pct"]["output_tokens_per_s"]["median"], 100)

    def test_short_warmup_and_short_measured_stream_rejected(self):
        for index in (0, 3):
            with self.subTest(index=index):
                directory = self.root / f"short-{index}"
                self.assertEqual(self.run_client(directory, Streams(10**9, short=index)), 1)
                row = json.loads((directory / "round-01" / f"request-{index:02d}.json").read_bytes())
                self.assertTrue(row["short"])
                with self.assertRaisesRegex(ValueError, "short fixed-length response"):
                    audit.audit(directory, self.b, self.manifest)

    def test_changed_config_or_request_hash_rejected(self):
        for path, key, wrong in (
            (self.a / "config.json", "min_tokens", [1, 1024, 1024, 0]),
            (self.b / "round-01/request-02.json", "request_sha256", "0" * 64),
        ):
            with self.subTest(key=key):
                raw = path.read_bytes()
                try:
                    path.write_text(json.dumps({**json.loads(raw), key: wrong}))
                    with self.assertRaises(ValueError):
                        audit.audit(self.a, self.b, self.manifest)
                finally:
                    path.write_bytes(raw)


if __name__ == "__main__":
    unittest.main()
