"""Host-only checks of the frozen holdout protocol. No production NPU claim."""
import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import torch

import xy_holdout30 as h


class HoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_geometry_and_seeds(self):
        src = Path(h.__file__).with_name("interleave30.py")
        start = next(n.value for n in ast.parse(src.read_text("utf-8")).body
                     if isinstance(n, ast.Assign) and getattr(n.targets[0], "id", None) == "STARTS")
        self.assertEqual(h.STARTS, tuple(ast.literal_eval(start)))
        self.assertEqual(h.CASES["decode"][1], (2,)*12+(1,))
        values = {name: [x+y for x, y in zip(q, hist)] for name, (_, q, hist) in h.CASES.items()}
        self.assertEqual(values["decode"][11], 33274)
        self.assertEqual(values["boundaries"], [255, 256, 257, 511, 512, 513])
        self.assertEqual(values["thousand"], [1023, 1024, 1025, 2049])
        self.assertEqual(values["edge64"], [32768, 32769, 65536, 65537])
        self.assertEqual(len({h.a.SEED, *(c[0] for c in h.CASES.values())}), 5)

    def test_frozen_sources(self):
        h.verify([256, 512])
        for bad in ([128], [256, 256], [], [256.0]):
            with self.assertRaises(ValueError):
                h.verify(bad)

    def test_noncontiguous_pages_and_tail(self):
        for case in h.SUITES["short"]:
            plan, x, ids, stores, live = h.fixture(case)
            self.assertEqual(int(live.sum()), sum(plan.histories))
            self.assertFalse(bool(live[:, 128].any()))
            self.assertTrue(bool((stores[0][~live] == 512).all()))
            self.assertFalse(bool((ids[ids >= 0].diff() == 1).all()))
            k, v = [s[:, :128] for s in stores]
            h.a._validate(x, k, v, ids, plan, x[:, :6].contiguous())
            self.assertEqual(h.a.digest(x), h.a.digest(h.fixture(case)[1]))
            data = h.a.dense_inputs(x, stores, ids, plan)
            changed = [buf.masked_fill(~live[:, :, None], torch.nan) for buf in stores]
            poisoned = h.a.dense_inputs(x, changed, ids, plan)
            for before, after in zip(data, poisoned):
                self.assertTrue(all(torch.equal(v, w) for v, w in zip(before, after)))

    def test_cpu_protocol_and_detection(self):
        def oracle(chunks, _device):
            return h.a.reference64(chunks).to(h.a.BF)

        def fake_binding(_fn, _key, fn):
            def trial(x, stores, table, plan, device):
                result = oracle(h.a.dense_inputs(x, stores, table, plan), device)
                if fn.keywords["kv_tile"] == 512:
                    result[0, 0, 1] = 100
                return result
            return trial

        with patch.object(h.a, "native", side_effect=oracle), patch.object(
                h.p, "_bind", side_effect=fake_binding):
            record = h.evaluate("boundaries", "cpu", [256, 512])
        first, second = record["groups"]
        self.assertTrue(first["exact_screen"])
        self.assertFalse(second["exact_screen"])
        self.assertFalse(record["exact_screen"])
        self.assertEqual(record["between_groups"]["differing"], 1)
        self.assertEqual(record["native_repeat"]["differing"], 0)
        self.assertEqual(second["requests"][0]["first"]["channel"], 1)
        self.assertEqual(second["differing_bf16_elements"], {
            "native": 1, "poison": 0, "causal": 0, "repeat": 0})


if __name__ == "__main__":
    unittest.main()
