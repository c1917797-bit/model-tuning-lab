import sys
from types import ModuleType
import unittest
from unittest.mock import patch

with patch.object(sys, "path", sys.path.copy()), patch.dict(
        sys.modules, {"receipt264": ModuleType("receipt264")}):
    import control295 as c


class Phases(unittest.TestCase):
    def setUp(self):
        self.trace, self.rows, self.tags = [], [], []
        for burst in range(12):
            for j, n in enumerate((1, 31)):
                step = 100*burst+j+1
                tag = bool(burst and j == 0)
                self.trace.append(dict(step=step, arrivals=[(0,0)]*n))
                self.rows.append(dict(pid=42, step=step, adds=n, status="ok", tagged=tag,
                                      active=tag and burst < 7))
                if tag:
                    self.tags.append(dict(pid=42, step=step, active=burst < 7, block=896,
                                          seen=True, eligible=True, aborted=False, solo=burst < 7))

    def test_native_first_remains_visible(self):
        rows = c.phases(self.trace, self.rows, self.tags, 42)
        self.assertEqual(len(rows), 12)
        self.assertEqual(sum(r["active"] for r in rows), 6)
        self.assertFalse(rows[0]["tagged"])
        self.assertFalse(rows[0]["active"])

    def test_reject_incomplete(self):
        for rows, events in ((self.rows[1:], self.tags), (self.rows, self.tags[1:]),
                             (self.rows[:-1], self.tags), (self.rows, self.tags+self.tags[:1])):
            with self.assertRaises(ValueError):
                c.phases(self.trace, rows, events, 42)

    def test_reject_activity_without_evidence(self):
        for key, value in [("active",True), ("status","engine_error"), ("adds",2), ("tagged",True)]:
            with patch.dict(self.rows[0], {key:value}), self.assertRaises(ValueError):
                c.phases(self.trace, self.rows, self.tags, 42)


if __name__ == "__main__":
    unittest.main()
