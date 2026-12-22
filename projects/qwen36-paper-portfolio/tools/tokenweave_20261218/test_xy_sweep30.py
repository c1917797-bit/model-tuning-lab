"""Offline accounting and dispatcher checks. Timers and kernels here are fake."""
from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

import xy_sweep30 as s


class Sweep(unittest.TestCase):
    def setUp(self):
        self.b = dict(physical=2, boot="boot", sources={"xy_linear30.py": "a"})
        self.k, self.n = 5120, 4096

    def row(self, m, scores, selected=None):
        cases = {}
        for g, ms in zip(s.GROUPS, scores):
            if ms is not None:
                cases[str(g)] = dict(exact=True, timing={"median_ms":ms},
                                     delta_pct=100*(1/ms-1))
            else:
                cases[str(g)] = dict(exact=False)
        return dict(m=m, k=self.k, n=self.n, native={"median_ms":1.0},
                    cases=cases, selected=selected)

    def test_dimensions_and_holdouts(self):
        self.assertEqual(list(map(len, s.SUITES.values())), [4, 4, 5])
        for name, suite in s.SUITES.items():
            for k, n in suite.values():
                self.assertEqual((k%s.TILE[2], n%s.TILE[1]), (0, 0))
            for quick in (True, False):
                tr, te = s.heights(name, quick)
                self.assertTrue(set(tr).isdisjoint(te))
                self.assertEqual(set(map(s.bucket, tr)), set(map(s.bucket, te)))
                self.assertTrue(all(m % 16 and m < s.bucket(m) for m in te))
                if not quick:
                    self.assertTrue({1,16,128,256,512,1024,2048,4096}.issubset(tr))

    def test_blind_height_and_full_key(self):
        train = [self.row(1, [.9, .7, .3]), self.row(128, [.8, .7, None])]
        search = s._calibrate(self.b, train)
        key = s._key(self.k, self.n, 113)
        self.assertEqual(search["entries"][key]["group"], 4)
        self.assertIsNone(s.online_group(search, self.b, self.k, self.n, 113))
        test = [self.row(113, [None, .8, None], 4)]
        table = s._validated(self.b, search, train, test)
        for m in (1, 128, 113):
            self.assertEqual(s.online_group(table, self.b, self.k, self.n, m), 4)
        for k, n, m in ((self.k, self.n, 16), (self.k, self.n+128, 113),
                        (self.k-64, self.n, 113), (self.k, self.n, 241)):
            self.assertIsNone(s.online_group(table, self.b, k, n, m))
        for changed in (dict(boot="next"),dict(physical=3),dict(sources={})):
            binding = dict(self.b, **changed)
            self.assertIsNone(s.online_group(table, binding, self.k, self.n, 113))
        broken = deepcopy(table)
        broken["entries"][key]["group"] = 1
        self.assertIsNone(s.online_group(broken, self.b, self.k, self.n, 113))

    def test_reject_reused_unmatched_failed_or_slow_holdout(self):
        training = [self.row(128, [None, .72, .9])]
        search = s._calibrate(self.b, training)
        for bad in (self.row(128, [None,.7,None], 4), self.row(113, [None,.6,None], 8),
                    self.row(113, [None,None,None], 4), self.row(113, [None,1.3,None], 4)):
            self.assertEqual(s._validated(self.b, search, training, [bad])["entries"], {})
        self.assertFalse(s._calibrate(self.b, [self.row(1,[None]*3)])["entries"])

    def test_useful_flops_and_bad_event(self):
        r = s.metrics([.125,.375], 17, 256, 512)
        self.assertEqual(r["useful_flops"], 2*17*256*512)
        self.assertEqual(r["rows_per_s"], 17*4000)
        self.assertEqual(r["useful_tflops"], 2*17*256*512/250000000)
        for samples in ([], [0.0], [-.3], [float("nan")]):
            with self.assertRaises(ValueError):
                s.metrics(samples, 17, 256, 512)

    def test_compare(self):
        z = torch.zeros(4, dtype=torch.bfloat16)
        self.assertTrue(s.compare(z, z)["exact"])
        self.assertEqual(s.compare(z, -z)["bf16_mismatches"], 4)
        nan = torch.full_like(z, torch.nan)
        self.assertFalse(s.compare(nan, nan)["exact"])
        with self.assertRaises(ValueError):
            s.compare(z, z.float())

    def exercise(self, kernel):
        events = []
        class Event:
            def __init__(self, enable_timing):
                self.enabled = enable_timing

            def record(self):
                events.append("record")

            def elapsed_time(self, other):
                assert events[-1] == "sync"
                return .5
        now = SimpleNamespace(synchronize=lambda:events.append("sync"))
        fake = SimpleNamespace(Event=Event, current_stream=lambda:now)
        module = SimpleNamespace(invoke=kernel)
        npu = SimpleNamespace(get_npu_format=lambda x:2)
        x = torch.eye(4, dtype=torch.bfloat16)
        row = dict(cases={})
        with patch.object(torch, "npu", fake, create=True):
            s._case(module, npu, x, x.clone(), s.GROUPS, 2, row)
        self.assertEqual(events.count("sync"), 2)
        return row

    def test_failed_preflight_and_timed_drift_never_get_speed(self):
        counts = {1:0,4:0,8:0}

        def invoke(x, w, out, group):
            counts[group] += 1
            if group == 1:  # no stores
                return out
            out.copy_(x)
            if group == 8 and counts[group] == 2:
                out[0,0] = 0
            return out

        row = self.exercise(invoke)
        self.assertEqual(row["order"], [0,4,8,8,4,0])
        self.assertEqual(counts, {1:1,4:3,8:3})
        self.assertIn("timing", row["cases"]["4"])
        for g in ("1","8"):
            self.assertNotIn("delta_pct", row["cases"][g])
            self.assertNotIn("timing", row["cases"][g])
            self.assertFalse(row["cases"][g]["exact"])

    def test_fatal_error_never_retried(self):
        calls = []

        def error(*args, **kwargs):
            calls.append(1)
            raise RuntimeError("compile error")

        with self.assertRaisesRegex(RuntimeError, "compile error"):
            self.exercise(error)
        self.assertEqual(calls, [1])


if __name__ == "__main__":
    unittest.main()
