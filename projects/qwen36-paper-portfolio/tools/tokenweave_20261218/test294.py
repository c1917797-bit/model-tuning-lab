import unittest

from reopen294 import match


class Join(unittest.TestCase):
    def setUp(self):
        self.starts = [j for j in range(1,13) for _ in range(32)]
        self.packets = [dict(first=14667+32*k, first_intake=1) for k in range(12)]
        self.rows = [dict(active=True, solo=True, seen=True, eligible=True, aborted=False,
                          block=896, pid=42, step=j) for j in range(2,13)]

    def test_keep_gap(self):
        result = match(self.starts, self.packets, 42, self.rows)
        self.assertIsNone(result[0]["event"])
        self.assertEqual(result[1]["first"], 14699)
        self.assertEqual(result[1]["event"], self.rows[0])
        self.assertEqual(len(result), 12)

    def test_never_infer_arm_or_later_gaps(self):
        for rows in (self.rows[1:], self.rows[:-1], self.rows+self.rows[:1],
                     [dict(self.rows[0], active=False), *self.rows[1:]],
                     [dict(self.rows[0], step=1), *self.rows]):
            with self.assertRaises(ValueError):
                match(self.starts, self.packets, 42, rows)
        with self.assertRaises(ValueError):
            match(self.starts, self.packets, 45, self.rows)


if __name__ == "__main__":
    unittest.main()
