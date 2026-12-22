"""Cross-card accounting controls independent of runtime torch and NPU."""
import unittest
from qa36 import aggregate, q


def synthetic():
    def block(b, name):
        arms = {a:dict(calls=138, measured=132, changed_vs_live=0, changed_vs_repeat=0,
                       changed_slot11=0, different_calls=0, different_measured=0,
                       median_ms=0.1, unique_measured=1, wins_vs_native=63,
                       median_extra_ms=0.004, changed_rows=[0]*25) for a in q.ARMS}
        return dict(block=b, layout=name, arms=arms)
    return [dict(rank=i, layouts=[block(j, name) for j in (0,1) for name in q.LAYOUTS])
            for i in range(4)]


class Recheck(unittest.TestCase):
    def test_alignment(self):
        rows = synthetic()
        a = rows[2]["layouts"][1]["arms"]["native"]
        a.update(different_calls=1, different_measured=1, unique_measured=2,
                 changed_vs_live=25, changed_slot11=25)
        a["changed_rows"][22]=25
        result = aggregate(rows)
        self.assertEqual(result["total_calls"], 6624)
        self.assertFalse(result["fix_proven"])
        native = result["arms"]["native"]
        self.assertEqual(native["unstable"], [[2,0,"rotate127"]])
        self.assertEqual(native["mismatch_by_rank"], [0,0,1,0])
        self.assertEqual(native["mismatch_by_layout"]["rotate127"], 1)
        self.assertEqual(native["changed_by_row"][22], 25)
        self.assertEqual(result["arms"]["q"]["wins"], 16*63)

    def test_coverage(self):
        with self.assertRaises(ValueError):
            aggregate(synthetic()[1:])

    def test_measurement(self):
        rows = synthetic()
        rows[1]["layouts"][1]["arms"]["q_mask"]["different_measured"] = 1
        with self.assertRaises(ValueError):
            aggregate(rows)

    def test_bad_event(self):
        rows = synthetic()
        rows[0]["layouts"][3]["arms"]["q"]["median_extra_ms"] = float("nan")
        with self.assertRaises(ValueError):
            aggregate(rows)
