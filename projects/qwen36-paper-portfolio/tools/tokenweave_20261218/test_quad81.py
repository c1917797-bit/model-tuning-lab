"""CPU-only positive and negative contracts for S81."""
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import quad81 as q


class Rows(list):
    def narrow(self, dim, offset, count):
        assert dim == 0
        return self[offset:offset+count]


class CPU:
    long = "int64"

    @staticmethod
    def cat(parts, dim):
        assert dim == 0
        return [v for part in parts for v in part]

    @staticmethod
    def tensor(values, dtype, device):
        assert device == "cpu" and dtype == "int64"
        return list(values)


class Layout(unittest.TestCase):
    def test_complete_domain(self):
        ledger = q.audit()
        self.assertEqual(ledger["widths"], 449)
        self.assertEqual(ledger["rows"], 3419584)
        self.assertEqual(ledger["crossing_rows"], 3140)
        self.assertEqual(ledger["rows"], ledger["restored_rows"])
        self.assertEqual(ledger["tail_range"], [1408, 2304])
        self.assertEqual(ledger["tail_below_1536_heights"], list(range(7168, 7296, 2)))
        self.assertEqual(ledger["all_plans_sha256"],
                         "7b1bfdf3e3c90148c1b7bdf5d3c3afd2a0578ba4b3464bec05ce2810b60f7357")
        self.assertEqual(ledger["native_mismatches"], 0)
        self.assertEqual(ledger["three_piece_mismatches"], 0)
        self.assertFalse(any(ledger[k] for k in ("physical_collective_verified", "formal",
                                                "performance", "device_measurement",
                                                "numerical_gate_passed", "model_claim")))

    def test_original_rows_and_ba(self):
        for n in (7168, 7184, 7200, 7722, 7218, 7696, 7712, 7212, 7294, 7296, 8064):
            k = q.width(n)
            route, inverse = q.describe(n, k)
            order, reverse = q.indices(CPU, "cpu", n, k)
            self.assertEqual(inverse, reverse)
            self.assertEqual(len(route["logical"]), 48)
            self.assertEqual(route["pieces"], [1920, 1920, 1920, n-5760])
            self.assertEqual(order[:160], list(range(160)))
            self.assertEqual(order[k:k+160], list(range(160, 320)))
            self.assertEqual(order[2*k:2*k+160], list(range(320, 480)))
            parts = [Rows(order[i:i+k]) for i in (0, k, 2*k)] + [Rows(order[3*k:])]
            self.assertEqual(q.restore(CPU, parts, n), list(range(n)))
            for role in ("norm2", "q"):
                inputs = [Rows((role, row) for row in p) for p in parts]
                self.assertEqual(q.restore(CPU, inputs, n, k), [(role, row) for row in range(n)])
            with self.assertRaisesRegex(ValueError, "piece size"):
                q.restore(CPU, parts[:3], n)

    def test_corrupt_span_or_inverse(self):
        n = 7200
        route, inv = q.describe(n)
        sizes, spans = route["pieces"], route["logical"]
        order, _ = q.permutations(n)
        with self.assertRaisesRegex(ValueError, "run count"):
            q.verify(n, sizes, order, inv, spans[:-1])
        spans[4][1] -= 1
        with self.assertRaisesRegex(ValueError, "invalid run"):
            q.verify(n, sizes, order, inv, spans)
        inv[1] = inv[0]
        with self.assertRaisesRegex(ValueError, "original row recovery"):
            q.verify(n, sizes, order, inv, q.runs(n))

    def test_bijective_but_wrong_zone(self):
        # Move one row between zones without losing/duplicating any row.
        # A bijection alone cannot protect the native reduction signature.
        n = 7200
        route, _ = q.describe(n)
        sizes, spans = route["pieces"], route["logical"]
        spans[0][2] += 1
        spans[4][1] += 1
        spans[4][2] -= 1
        inv = q.inverse_runs(sizes, spans)
        order = [0]*n
        for j, i in enumerate(inv):
            order[i] = j
        self.assertEqual([order[i] for i in inv], list(range(n)))
        with self.assertRaisesRegex(ValueError, "native K64"):
            q.verify(n, sizes, order, inv, spans)

    def test_bad_arguments_and_binding(self):
        for n in (7166, 7169, 8066, True, 7184.):
            with self.assertRaises(ValueError):
                q.permutations(n)
        for k in (1920., 2304, 2688, False):
            with self.assertRaises(ValueError):
                q.describe(7200, k)
        with patch.dict(q.PINS, {"tri21_flow.py": "0"*64}):
            with self.assertRaisesRegex(ValueError, "parent drift"):
                q.certify(7200)
        with patch.object(q.tri21_flow, "LAYOUT", ""):
            with self.assertRaisesRegex(ValueError, "three-piece binding"):
                q.certify(7200)

    def test_independent_recheck(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"plan.json"
            record = q.certify(7184)
            args = ["quad81.py", "--rows", "7184", "--check", str(p)]
            with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO) as out:
                p.write_text(json.dumps(record), encoding="utf-8")
                q.main()
                self.assertEqual(json.loads(out.getvalue()), record)
                record["numerical_gate_passed"] = True
                p.write_text(json.dumps(record), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "report drift"):
                    q.main()


if __name__ == "__main__":
    unittest.main()
