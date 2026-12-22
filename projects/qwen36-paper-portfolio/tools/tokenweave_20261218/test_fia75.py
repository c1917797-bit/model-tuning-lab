"""Synthetic S75 evidence only. No NPU, service, live data or timing claim."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import fia75 as f


REF = "1"*64


def receipt(arm, vector=40):
    baseline = [[20, vector], [20, vector]]
    active = [[20, vector], [20, f.VECTOR if arm else vector]]
    return [baseline, active, deepcopy(active), deepcopy(baseline)]


def evidence():
    def block(arm):
        return dict(arm=arm, proof=receipt(arm), ids=[0]*(f.WARM+f.REPS),
                    device_ns=[1]*f.WARM + [500000+arm*5000]*f.REPS)
    blocks = [[block(a) for a in f.order(i)] for i in range(f.N_BLOCKS)]
    scores = [dict(sha256=REF, nonfinite=0, rows=[0]*25)]
    return blocks, scores, REF


def report(args):
    blocks, scores, ref = args
    data = dict(rank=2, physical=4, logical=0, manifest=f.CAPTURE[2], owner=f.OWNER,
                role="Aobs", layer=3, step=824, kv_rows=2*sum(f.base.LENGTHS),
                reference=ref, blocks=blocks, scores=scores, source=f.source(), sources=f.PINS,
                plan=f.PLAN, args=f.base.KW, args_sha256=f.args_digest(), torch="cpu",
                torch_npu="mock", summary=f.summarize(*args))
    return json.loads(json.dumps(data, allow_nan=False))


class PrivateBudget(unittest.TestCase):
    def test_verify_real_chain_and_pin_failure(self):
        f.verify()
        with patch.object(f.old, "source", return_value="0"*64):
            with self.assertRaisesRegex(ValueError, "reader drift"):
                f.verify()
        with patch.object(f.old, "verify", side_effect=ValueError("old dependency")):
            with self.assertRaisesRegex(ValueError, "old dependency"):
                f.verify()

    def test_proof(self):
        for arm in (0, 1):
            values = receipt(arm)
            saved = deepcopy(values)
            f.proof(values, arm)
            self.assertEqual(values, saved)
            with self.assertRaises(ValueError):
                f.proof(values, 1-arm)
        for stage, stream, field, value in ((0, 1, 0, 19), (1, 0, 1, 20), (1, 1, 0, 19),
                                            (2, 1, 1, 40), (3, 1, 1, 20), (1, 1, 1, 20.0)):
            values = receipt(1)
            values[stage][stream][field] = value
            with self.subTest(stage=stage, value=value), self.assertRaises(ValueError):
                f.proof(values, 1)
        with self.assertRaises(ValueError):
            f.proof(receipt(1, f.VECTOR), 1)

    def test_full_schedule_and_no_credit(self):
        self.assertEqual([f.order(i) for i in range(4)], [[0, 1], [1, 0], [1, 0], [0, 1]])
        args = evidence()
        before = deepcopy(args)
        result = f.summarize(*args)
        self.assertEqual(args, before)
        self.assertTrue(result["exact"])
        self.assertFalse(any(result[k] for k in ("formal", "numerical_gate_passed", "device_tiling_proven")))
        self.assertEqual(result["active"], receipt(1)[1])
        self.assertEqual(result["restored"], receipt(1)[0])
        for name, us in (("native", 500.0), ("limited", 505.0)):
            self.assertEqual(result[name]["calls"], 8704)
            self.assertEqual(result[name]["measured"], 8192)
            self.assertEqual(result[name]["median_device_us"], us)
        self.assertEqual(f.audit(report(args)), result)

    def test_warm_and_measured_failures_keep_all_counts(self):
        blocks, scores, ref = evidence()
        scores.extend([dict(sha256="2"*64, nonfinite=0, rows=[0]*22+[2, 3, 0]),
                       dict(sha256="3"*64, nonfinite=2, rows=[1]+[0]*22+[1, 2])])
        blocks[0][0]["ids"][0] = 1
        blocks[1][1]["ids"][f.WARM] = 1
        blocks[1][0]["ids"][-1] = 2
        args = blocks, scores, ref
        before = deepcopy(args)
        result = f.summarize(*args)
        self.assertEqual(args, before)
        self.assertFalse(result["exact"])
        a, b = result["native"], result["limited"]
        self.assertEqual((a["different_from_capture"], a["changed_words"], a["changed_slot11"]),
                         (2, 10, 10))
        self.assertEqual(a["different_from_first"], a["calls"]-2)
        self.assertEqual(a["changed_rows"], [0]*22+[4, 6, 0])
        self.assertEqual((b["different_from_capture"], b["changed_words"], b["changed_slot11"]),
                         (1, 4, 1))
        self.assertEqual((b["nonfinite_calls"], b["nonfinite_words"]), (1, 2))
        doc = report(args)
        saved = deepcopy(doc)
        self.assertEqual(f.audit(doc), result)
        self.assertEqual(doc, saved)
        doc["summary"]["exact"] = True
        with self.assertRaisesRegex(ValueError, "recomputed"):
            f.audit(doc)

    def test_either_arm_alone_can_fail(self):
        for arm in (0, 1):
            blocks, scores, ref = evidence()
            scores.append(dict(sha256="2"*64, nonfinite=0, rows=[1]+[0]*24))
            blocks[0][arm]["ids"][0] = 1
            self.assertFalse(f.summarize(blocks, scores, ref)["exact"])

    def test_reject_incomplete_or_forged_records(self):
        for mutate in (lambda b, s: b.pop(), lambda b, s: b[1].reverse(),
                       lambda b, s: b[0][0]["ids"].pop(),
                       lambda b, s: b[1][0]["ids"].__setitem__(0, True),
                       lambda b, s: b[0][1]["device_ns"].__setitem__(4, 0),
                       lambda b, s: b[1][0].update(proof=receipt(1, 39)),
                       lambda b, s: s.append(dict(sha256="2"*64, nonfinite=0, rows=[1]*25)),
                       lambda b, s: s[0]["rows"].__setitem__(22, 1)):
            args = evidence()
            mutate(*args[:2])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                f.summarize(*args)
        data = report(evidence())
        for key, value in (("step", 822), ("layer", 11), ("logical", 1), ("physical", 5),
                           ("role", "Bobs"), ("source", "0"*64), ("plan", {}),
                           ("sources", {}), ("args", {}), ("manifest", f.CAPTURE[0])):
            with self.subTest(key=key), self.assertRaises(ValueError):
                f.audit(dict(data, **{key: value}))


if __name__ == "__main__":
    unittest.main()
