"""Synthetic row geometry with the real frozen K64 signature reader."""
import json
from types import SimpleNamespace as NS
import unittest

import first57 as f
import range113 as r
import tree_path23 as trees


def side(swapped=False):
    a = NS(rows={}, first={}, proj={})
    for i, key in enumerate(f.MEASURED):
        rank = 1-i if swapped and i < 2 else i
        row = 600 if rank == 1 else 0
        q = 7200-row
        slot = int(bool(row))
        pre = [("prior-private", 0, row, 0)] if row else []
        token = "private-"+key
        loc = dict(slot=slot, row=row, local=row, q=q, start=0, step=1+rank,
                   total=7200, length=7200, split=False)
        a.first[key] = dict(prompt=token, worker=rank, history=[(0, q, slot, row, 7200, slot+1)],
                            peers=[pre+[(token, 0, q, 0)]])
        a.proj[key, 0] = dict(inputs=["x"]*4, local_sums=["y"]*4, reduced=str(row), loc=loc)
        a.rows[key] = dict(submit=i)
    return a


class Bands(unittest.TestCase):
    def setUp(self):
        self.bands = r.Bands(trees, list(range(12)))

    def test_equal_adjacent_and_nonadjacent_classes(self):
        bands = r.Bands(trees, [0, 0, 1, 0]+list(range(4, 12)))
        sig = bands.signature(0, 7200)
        self.assertEqual(bands.intervals(7200, 7199, sig), [(0, 1199), (1800, 2399)])
        self.assertEqual(bands.intervals(7200, 300, sig), [(0, 300)])
        self.assertEqual(r.nearest(bands.intervals(7200, 7199, sig), 1700), 100)
        self.assertIsNone(r.nearest([], 9))

    def test_rows_crossing_boundaries_are_not_rounded(self):
        sig = self.bands.signature(600, 7201)
        self.assertEqual(len(sig), 2)
        self.assertEqual(self.bands.intervals(7201, 7200, sig), [(600, 600)])
        self.assertEqual(self.bands.intervals(7200, 7199, sig), [])

    def test_whole_chunk_and_row_constraints_are_distinct(self):
        a, b = side(), side(True)
        x = r.zero(a, "request-01", self.bands)
        y = r.zero(b, "request-01", self.bands)
        move = r.crossed(x, y, self.bands)
        self.assertEqual((move["row_only"], move["height_only"]), ("changed", "same"))
        self.assertEqual(move["any_row"], 600)
        self.assertIsNone(move["whole_chunk"])
        self.assertFalse(move["old_row_fits_new_chunk"])
        self.assertEqual(r.placement(y)["signed_slack"], [0, 599])
        self.assertEqual(r.placement(y)["fixed_chunk_signed_slack"], [0, 0])

    def test_reordered_members_do_not_imply_rank_geometry_changed(self):
        out = r.compare(side(), side(True), self.bands, 2)
        self.assertEqual(out["rank_geometry"]["same_tree"], 32)
        self.assertEqual(out["rank_geometry"]["same_key"], 30)
        self.assertEqual(out["changed_preceding_rows"], {"prefill": 2})
        self.assertEqual(out["tree_changes_among_same_field"]["submit"], 2)
        self.assertNotIn("private", json.dumps(out))

    def test_fail_closed_on_split_or_observed_conflict(self):
        a, b = side(), side(True)
        loc = b.proj["request-00", 0]["loc"]
        loc.update(split=True, length=3600, local=0)
        with self.assertRaisesRegex(f.Invalid, "split"):
            r.zero(b, "request-00", self.bands)
        loc["local"] = 300
        b.proj["request-00", 0]["reduced"] = "0"
        with self.assertRaisesRegex(f.Invalid, "anchor drift"):
            r.compare(a, b, self.bands, 2)


if __name__ == "__main__":
    unittest.main()
