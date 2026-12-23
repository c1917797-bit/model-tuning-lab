"""CPU contract tests only. No NPU or service conclusions."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import torch as t
import fia124 as f
import test_fia87 as old
from test_fia82 import body, Clock


def fixture(**kw):
    args = old.sample(**kw)
    record = old.record(*args)
    for pair in record["blocks"]:
        row = next(r for r in pair if r["mode"] == "v2")
        row.update(options=deepcopy(f.V2),
                   lse=dict(dtype="torch.float32", shape=[25, 6, 1], numel=150, calls=68,
                            nonfinite=[0]*68, sha256="d"*64))
    return dict(record, source=f.source(), sources=f.PINS, plan=f.PLAN, summary=f.summarize(*args))


class Trial(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        old_threads = t.get_num_threads()
        t.set_num_threads(1)
        cls.addClassCleanup(t.set_num_threads, old_threads)

    def test_only_one_option_changed(self):
        src = body()
        trial = f.translate(src)
        self.assertEqual(f.options(trial), dict(f.s.V2, return_softmax_lse=True))
        self.assertIs(f.s.V2["return_softmax_lse"], False)
        for k in f.TENSORS:
            self.assertIs(trial[k], src[k])
        self.assertEqual(len(trial["actual_seq_kvlen"]), 13)
        self.assertEqual(tuple(src["query"].shape), (25, 6, 256))

    def test_real_calls_then_lse_checks(self):
        src = body()
        clock = Clock()
        seen = []
        def op(**kw):
            seen.append(f.options(kw))
            lse = t.ones(25, 6, 1)
            y = kw["query"].clone()
            if len(seen) == 1:
                lse[-1, -1, 0] = float("nan")
            if len(seen) == 2:
                y[-1, -1, 1] = +0.0  # one BF16 sign bit
            return y, lse
        scores = []
        with patch.object(t, "npu", clock, create=True), patch.dict(f.PLAN, warm=1, reps=2), \
                patch.object(f, "perf_counter_ns", side_effect=[1000, 1301000]):
            record = f.invoke(t, {"v2": op}, src, "v2", src["query"], scores)
            self.assertTrue(f.failed(record, scores, scores[0]["sha256"]))
        self.assertEqual(clock.syncs, 2)
        self.assertEqual(seen, [f.V2]*3)
        self.assertEqual(record["ids"], [0, 1, 0])
        self.assertEqual(scores[1]["rows"], [0]*24+[1])
        self.assertEqual(record["ns"], [520000]*3)
        self.assertEqual(record["wall_ns"], 1300000)
        self.assertEqual(record["lse"]["nonfinite"], [1, 0, 0])
        self.assertEqual(record["lse"]["shape"], [25, 6, 1])
        self.assertEqual(record["lse"]["dtype"], "torch.float32")

    def test_invalid_or_aliased_lse(self):
        a = t.zeros(150)
        for values in ([], [None], [t.empty(0)], [a[:149]], [a.bfloat16()], [a, a],
                       [a, a.clone().reshape(25, 6)]):
            with self.assertRaises(ValueError):
                f.lse_proof(t, values, a.device, set())
        with self.assertRaises(ValueError):
            f.lse_proof(t, [a], a.device, {a.untyped_storage().data_ptr()})

    def test_pair_stop_both_orders_and_lse_only(self):
        for i in (0, 1, 2, 127):
            data = fixture(stop=i)
            out = f.round_trip(data)["summary"]
            self.assertFalse(out["exact"])
            self.assertEqual(out["arms"]["v2"]["rejected_block"], i)
            self.assertEqual(out["arms"]["native"]["calls"], (i+1)*68)
            self.assertEqual(out["arms"]["v2"]["lse_calls"], (i+1)*68)
            blocks = data["blocks"]
            last = next(r for r in blocks[-1] if r["mode"] == "v2")
            last["ids"][0] = 0
            last["lse"]["nonfinite"][67] = 1
            data["summary"] = f.summarize(blocks, data["scores"], data["reference"])
            out = f.audit(data)
            self.assertFalse(out["exact"])
            self.assertEqual(out["arms"]["v2"]["lse_nonfinite_calls"], 1)
            self.assertEqual(out["arms"]["v2"]["rejected_block"], i)
            self.assertEqual(out["arms"]["v2"]["different_from_capture"], 0)
            blocks[-1].pop()
            with self.assertRaises(ValueError):
                f.audit(data)

    def test_boundaries_and_negative_gates(self):
        for kwargs, expected in ((dict(wall=525000, device=525000), True),
                                 (dict(wall=525001), False), (dict(device=525001), False),
                                 (dict(native=None), False)):
            out = f.audit(fixture(**kwargs))
            self.assertEqual(out["exact"], expected)
            self.assertEqual(out["arms"]["v2"]["lse_calls"], 8704)
            self.assertFalse(any(out[k] for k in ("formal", "numerical_gate_passed",
                                                  "throughput_claim", "drift_resolved")))

    def test_bad_evidence(self):
        for change in (dict(dtype="torch.float16"), dict(shape=[]), dict(numel=149),
                       dict(calls=67), dict(nonfinite=[0]*67), dict(sha256="x")):
            data = fixture(stop=1)
            data["blocks"][0][1]["lse"].update(change)
            with self.assertRaises(ValueError):
                f.audit(data)
        data = fixture(stop=1)
        data["blocks"][0][1]["lse"]["nonfinite"][0] = 1
        with self.assertRaises(ValueError):
            f.audit(data)
        data = fixture(stop=1)
        data["blocks"][0][1]["options"]["return_softmax_lse"] = False
        with self.assertRaises(ValueError):
            f.audit(data)
        with patch.object(f.s, "source", return_value="0"*64), self.assertRaises(ValueError):
            f.verify()

    def test_cli(self):
        data = fixture(stop=1)
        def legacy(args, code):
            with patch.object(sys, "argv", ["fia124.py"]+args), redirect_stdout(StringIO()) as buf, \
                    self.assertRaises(SystemExit) as exc:
                f.main()
            self.assertEqual(exc.exception.code, code)
            return json.loads(buf.getvalue())
        self.assertEqual(legacy(["--inspect"], 0)["plan"], f.PLAN)
        with patch.object(f, "run", return_value=data):
            self.assertEqual(legacy(["--rank", "1", "dummy", f.CAPTURE[1]], 2), data)
        with patch.object(Path, "is_file", return_value=True), \
                patch.object(Path, "is_symlink", return_value=False), \
                patch.object(Path, "read_bytes", return_value=json.dumps(data).encode()), \
                patch.object(f, "source", return_value=data["source"]), patch.object(f, "verify"):
            self.assertEqual(legacy(["--audit", "file"], 0), data["summary"])
        with patch.object(sys, "argv", ["fia124.py", "pin", "1"]), redirect_stdout(StringIO()) as buf:
            self.assertEqual(f.main(), 0)
        self.assertEqual(buf.getvalue().strip(), f.CAPTURE[1])


if __name__ == "__main__":
    unittest.main()
