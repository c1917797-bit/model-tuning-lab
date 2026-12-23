"""CPU contract checks. No NPU import or access to remote captures."""
import json
from pathlib import Path
import unittest

import stripe104 as s


def example(shape):
    def item(elapsed, peak):
        return dict(wall_ms=elapsed, device_ms=elapsed, peak=peak, changes=[0]*3)
    samples = [dict(order=("AB", "BA")[i % 2], A=item(8.0, 100), B=item(7.5, 95))
               for i in range(14)]
    return dict(geometry=s.geometry(*shape),
                probe={a: {k: [0]*3 for k in s.FIELDS} for a in "AB"}, samples=samples)


def report(card):
    return dict(config=s.config(card), frames=[example(shape) for shape in s.GEOM])


class TestStripe104(unittest.TestCase):
    def test_s38(self):
        for shape, widths in zip(s.GEOM, ((2304, 2304, 2576), (2304, 2304, 2592),
                                         (2688, 2688, 2346), (2304, 2304, 2610))):
            self.assertEqual(list(widths), s.geometry(*shape)["pieces"])
        with self.assertRaises(ValueError):
            s.parts(7199)

    def test_paired_columns_and_full_k(self):
        try:
            import torch as t
        except ImportError:
            self.skipTest("local test requires PyTorch CPU")
        # Small, exact integer-valued data. The stand-in activation is deliberately
        # asymmetric in its operands, so reversed gate/up order cannot pass.
        w = (t.arange(12*5).reshape(12, 5) % 7 - 3).float()
        x = (t.arange(5*7).reshape(7, 5) % 5 - 1).float()
        wd = (t.arange(5*6).reshape(5, 6) % 11 - 5).float()
        packed = s.split_weights(t, w)
        self.assertTrue(t.equal(packed[0], w[[0, 1, 2, 6, 7, 8]]))
        self.assertTrue(t.equal(packed[1], w[[3, 4, 5, 9, 10, 11]]))
        gate, up = (x @ w.T).chunk(2, 1)
        act = (gate + 2)*up
        target = act @ wd.T

        def activation(value):
            a, b = value.chunk(2, 1)
            return (a + 2)*b

        for weights in ((w,), packed):
            probe = []
            y = s.ffn(t, activation, x, weights, wd, probe)
            self.assertEqual(len(probe), 3)
            for a, b in zip(probe, (gate, up, act)):
                self.assertTrue(t.equal(a, b))
            self.assertTrue(t.equal(y, target))
            self.assertTrue(t.equal(s.ffn(t, activation, x, weights, wd), target))
        with self.assertRaises(ValueError):
            s.split_weights(t, w[:10])

    def test_independent_coverage(self):
        group = json.loads(json.dumps([report(c) for c in range(2, 6)]))
        self.assertFalse(s.audit(group[:1])["eligible_for_tp4"])
        self.assertTrue(s.audit(group)["eligible_for_tp4"])
        for bad in (group[:3], group[:3]+group[:1]):
            with self.assertRaises(ValueError):
                s.audit(bad)
        group[3]["config"]["formal"] = True
        with self.assertRaises(ValueError):
            s.audit(group)

    def test_probe_rejection(self):
        shape = s.GEOM[0]
        for arm in "AB":
            for key in s.FIELDS:
                f = example(shape)
                f["probe"][arm][key][2] = 1
                with self.assertRaises(ValueError):
                    s.assess(f, shape)
                f["samples"] = []
                outcome = s.assess(f, shape)
                self.assertFalse(outcome["eligible"])
                self.assertFalse(outcome["exact"])
                self.assertEqual(outcome["mismatches"][arm][key], 1)

    def test_tail_rejection(self):
        shape = s.GEOM[0]
        f = example(shape)
        f["samples"][3]["B"]["changes"][2] = 1
        with self.assertRaises(ValueError):
            s.assess(f, shape)
        f["samples"] = f["samples"][:4]
        del f["samples"][-1]["A"]
        self.assertEqual(s.assess(f, shape)["rejected"], "B")

    def test_no_partial_or_reordered_timing(self):
        shape = s.GEOM[0]
        for mutation in (lambda rows: rows.pop(), lambda rows: rows[4].update(order="BA"),
                         lambda rows: rows[3]["B"].update(device_ms=float("nan")),
                         lambda rows: rows[6]["A"].update(changes=[0, 0])):
            f = example(shape)
            mutation(f["samples"])
            with self.assertRaises(ValueError):
                s.assess(f, shape)

    def test_two_clocks_wins_and_peak(self):
        shape = s.GEOM[0]
        f = example(shape)
        rows = f["samples"]
        rows[0]["B"].update(wall_ms=90.0, peak=999)
        self.assertTrue(s.assess(f, shape)["eligible"])
        rows[-1]["B"]["peak"] = 101
        self.assertFalse(s.assess(f, shape)["eligible"])
        rows[-1]["B"]["peak"] = 100
        for row in rows[-3:]:
            row["B"]["device_ms"] = 8.1
        self.assertFalse(s.assess(f, shape)["eligible"])
        rows[-1]["B"]["device_ms"] = 7.5
        self.assertTrue(s.assess(f, shape)["eligible"])
        for row in rows:
            row["B"]["wall_ms"] = 7.75
        self.assertFalse(s.assess(f, shape)["eligible"])

    def test_owner_contract(self):
        folder = Path(__file__).resolve().parent
        text = (folder/"relay104.sh").read_text(encoding="utf-8")
        self.assertIn('single "$tag" "$card" "$duration"', text)
        self.assertIn('NPU $card[[:space:]]', text)
        self.assertIn('until_arg=$4', text)
        self.assertIn('previous=$(realpath -e "$3")', text)
        self.assertIn('time.CLOCK_BOOTTIME', text)
        self.assertNotIn("flock ", text)
        worker = (folder/"stripe104_owner.sh").read_text(encoding="utf-8")
        self.assertIn('QWEN_RUN_EVIDENCE', worker)
        self.assertIn('ASCEND_RT_VISIBLE_DEVICES', worker)


if __name__ == "__main__":
    unittest.main()
