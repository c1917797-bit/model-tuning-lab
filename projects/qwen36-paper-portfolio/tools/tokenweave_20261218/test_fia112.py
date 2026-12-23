"""S112 synthetic receipt tests. No device or live input access."""
from copy import deepcopy
import json
import unittest

import fia112 as f


def case(n=1, errors=()):
    def block(arm):
        a = [[20, 40], [20, 40]]
        b = [[20, 40], [13, 26] if arm else [20, 40]]
        return dict(arm=arm, proof=deepcopy([a, b, b, a]), ids=[0]*68,
                    device_ns=[1]*4+[500000+arm*5000]*64)
    blocks = [[block(a) for a in f.s.order(i)] for i in range(n)]
    ref = "1"*64
    scores = [dict(sha256=ref, nonfinite=0, rows=[0]*25)]
    if errors:
        scores.append(dict(sha256="2"*64, nonfinite=0, rows=[0]*22+[255, 254, 0]))
    for pair, arm, index in errors:
        record, = (r for r in blocks[pair] if r["arm"] == arm)
        record["ids"][index] = 1
    return blocks, scores, ref


def record(args):
    blocks, scores, ref = args
    data = dict(rank=2, physical=4, logical=0, manifest=f.s.CAPTURE[2], owner=f.s.OWNER,
                role="Aobs", layer=3, step=824, kv_rows=2*sum(f.s.base.LENGTHS),
                reference=ref, blocks=blocks, scores=scores, source=f.source(), sources=f.PINS,
                plan=f.PLAN, args=f.s.base.KW, args_sha256=f.s.args_digest(), torch="cpu",
                torch_npu="2.10.0.post7", summary=f.summarize(*args))
    return json.loads(json.dumps(data, allow_nan=False))


class TestPairedBudget(unittest.TestCase):
    def test_scoped_budget_and_restore(self):
        run = f.build()
        self.assertIsNot(run, f.s.run)
        self.assertIsNot(run.__globals__["block"], f.s.block)
        self.assertIs(f.s.block.__globals__["proof"], f.s.proof)
        self.assertEqual(f.s.VECTOR, 20)
        block = case()[0][0][1]
        f.proof(block["proof"], 1)
        for stage, stream, dim, n in ((0, 0, 0, 19), (1, 0, 0, 13), (1, 1, 1, 20),
                                       (2, 1, 0, 20), (3, 1, 1, 26), (3, 0, 1, 40.0)):
            receipt = deepcopy(block["proof"])
            receipt[stage][stream][dim] = n
            with self.assertRaises(ValueError):
                f.proof(receipt, 1)

    def test_early_candidate_exit(self):
        entry = record(case(errors=[(0, 1, 0), (0, 1, 67)]))
        result = f.audit(entry)
        self.assertTrue(result["stopped_early"])
        self.assertEqual(result["first_block_changed_rows"], [22, 23])
        self.assertEqual(result["first_block_changed_words"], 1018)
        self.assertEqual(result["first_block_changed_calls"], 2)
        self.assertFalse(result["candidate_screen_exact"])
        self.assertFalse(result["native_drift"])
        self.assertFalse(result["formal"])
        self.assertFalse(result["exact"])
        self.assertFalse(result["device_tiling_proven"])

    def test_native_drift_cannot_end_screen(self):
        with self.assertRaisesRegex(ValueError, "early stop"):
            f.summarize(*case(2, [(0, 0, 0)]))
        result = f.audit(record(case(128, [(0, 0, 0)])))
        self.assertFalse(result["exact"])
        self.assertTrue(result["candidate_screen_exact"])
        self.assertTrue(result["native_drift"])
        self.assertEqual(result["limited"]["calls"], 8704)
        self.assertEqual(result["device_ratio"], 1.01)

    def test_no_pass_on_truncation_or_skipped_drift(self):
        for args in (case(1), case(2, [(0, 1, 1)]), case(4, [(1, 1, 1), (3, 1, 0)])):
            with self.assertRaisesRegex(ValueError, "early stop"):
                f.summarize(*args)
        result = f.audit(record(case(128)))
        self.assertTrue(result["exact"])
        self.assertFalse(result["performance_credit"])
        result = f.audit(record(case(3, [(2, 1, 11)])))
        self.assertTrue(result["stopped_early"])
        self.assertEqual(result["first_block_changed_calls"], 0)
        self.assertEqual(result["block_pairs"], 3)

    def test_binding_and_finite_checks(self):
        args = case(1, [(0, 1, 1)])
        args[1][1]["nonfinite"] = 1
        data = record(args)
        self.assertEqual(f.audit(data)["limited"]["nonfinite_calls"], 1)
        for k, v in (("torch_npu", "wrong"), ("source", "0"*64), ("plan", f.s.PLAN),
                     ("summary", {}), ("physical", 3)):
            with self.assertRaises(ValueError):
                f.audit(dict(data, **{k: v}))


if __name__ == "__main__":
    unittest.main()
