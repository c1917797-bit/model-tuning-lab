"""Admission-only checks. No model or NPU use."""
from pathlib import Path
import unittest

import native135 as n


class Order(unittest.TestCase):
    def setUp(self):
        self.rows = {k:dict(first=320-i, ids=[99]) for i,k in enumerate(n.w.f.MEASURED)}

    def test_only_arrival_order(self):
        out = n.order(self.rows)
        self.assertEqual(out, list(n.w.f.KEYS[:2])+list(reversed(n.w.f.MEASURED)))
        for v in self.rows.values():
            v["ids"] = []
        self.assertEqual(out, n.order(self.rows))

    def test_no_missing_or_ambiguous_time(self):
        bad = dict(self.rows)
        bad.pop("request-00")
        with self.assertRaises(ValueError):
            n.order(bad)
        self.rows["request-13"]["first"] = self.rows["request-00"]["first"]
        with self.assertRaises(ValueError):
            n.order(self.rows)

    def test_identity_binding(self):
        script = Path(__file__).with_name("relay135.sh").read_text(encoding="utf-8")
        self.assertIn('"/proc/$$/stat"', script)
        self.assertNotIn('"/proc/$/stat"', script)
        self.assertIn('"$$" "$ticks" > relay135/identity',script)
        self.assertIn('[[ $ticks =~ ^[0-9]+$ ]]',script)


if __name__ == "__main__":
    unittest.main()
