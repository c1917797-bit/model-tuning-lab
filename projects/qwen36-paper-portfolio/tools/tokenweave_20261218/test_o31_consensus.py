"""Synthetic receipt tests for the four-shard offline eligibility screen."""
import copy
from hashlib import sha256
import unittest

import o31_consensus as c


def data():
    reports = []
    for rank in range(4):
        frames = []
        for step in (17, 48):
            f = c.geometry(step)
            pre = dict(exact=True, pieces=[dict(rows=n, elements=n*5120, finite=True,
                                               count=0, first=None) for n in f["pieces"]])
            hashes = {k: sha256(f"{rank}-{step}-{k}".encode()).hexdigest()
                      for k in ("x", "wo", "o")}
            f.update(source_weight_fmt=2, source_digests=hashes, exact=True, groups=[],
                     native=copy.deepcopy(pre), native_nd=copy.deepcopy(pre))
            for g, saved in zip((1, 4, 8), (0.32, 0.44, 0.38)):
                pairs = []
                for i in range(14):
                    av = 1.25 + .025*rank
                    bv = av - saved + .009*rank
                    pairs.append(dict(order="AB" if i%2 == 0 else "BA",
                                      A=dict(device_ms=av, wall_ms=av+.2, peak=100, changes=[0]*3),
                                      B=dict(device_ms=bv, wall_ms=bv+.2, peak=99, changes=[0]*3)))
                timing = dict(exact=True, pairs=pairs, **c.summary(pairs[2:]))
                f["groups"].append(dict(group=g, preflight=copy.deepcopy(pre),
                                        timing=timing, exact=True))
            frames.append(f)
        reports.append(dict(**c.EXPECTED, torch="version", torch_npu="version",
                            rank=rank, physical=rank+2, frames=frames, exact=True))
    return reports


class ConsensusTests(unittest.TestCase):
    def setUp(self):
        self.reports = data()

    def test_select_same_group_across_ranks(self):
        result = c.analyze(self.reports[::-1])
        self.assertTrue(result["exact"])
        self.assertEqual(result["physical_by_source_rank"], [2, 3, 4, 5])
        self.assertEqual(result["eligible_steps"], [17, 48])
        for frame in result["frames"]:
            self.assertEqual(frame["next_group"], 4)
            best = frame["groups"][1]
            self.assertEqual(best["weakest"]["wall"]["rank"], 3)
            self.assertAlmostEqual(best["conservative_ms_saved"], .44-.009*3)

    def test_weakest_rank_floor_rejects_all_groups(self):
        for g in self.reports[0]["frames"][0]["groups"]:
            tm = g["timing"]
            for row in tm["pairs"][2:]:
                row["B"]["device_ms"] = row["A"]["device_ms"] - .26099
            tm.update(c.summary(tm["pairs"][2:]))
        result = c.analyze(self.reports)
        self.assertIsNone(result["frames"][0]["next_group"])
        for g in result["frames"][0]["groups"]:
            self.assertIn("r0.device.floor", g["reasons"])
            self.assertTrue(g["exact"])
            self.assertFalse(g["eligible"])
        self.assertEqual(result["eligible_steps"], [48])

    def test_per_pair_max_not_max_of_medians(self):
        streams = []
        for i, r in enumerate(self.reports):
            tm = r["frames"][0]["groups"][1]["timing"]
            pairs = tm["pairs"][2:]
            streams.append(pairs)
            for j, p in enumerate(pairs):
                p["A"]["wall_ms"] = 4 if j%4 == i else 1
                p["B"]["wall_ms"] = 2 if j%4 == i else .5
            tm.update(c.summary(pairs))
        result = c.envelope(streams)
        self.assertEqual(result["wall"]["paired_ms_saved"], 2)
        self.assertEqual(c.summary(streams[0])["wall"]["paired_ms_saved"], .5)

    def test_direction_peak_and_warmup(self):
        tm = self.reports[2]["frames"][0]["groups"][1]["timing"]
        tm["pairs"][0]["A"]["wall_ms"] = 100
        tm["pairs"][3]["B"]["peak"] = 101
        for row in tm["pairs"][3:12:2]:
            row["B"]["wall_ms"] = 8
        tm.update(c.summary(tm["pairs"][2:]))
        result = c.analyze(self.reports)
        g = result["frames"][0]["groups"][1]
        self.assertIn("r2.wall.BA", g["reasons"])
        self.assertIn("r2.peak", g["reasons"])
        self.assertEqual(g["by_rank"][2]["wall"]["wins"], 7)
        self.assertEqual(result["frames"][0]["next_group"], 8)

    def test_numerical_rejection_retained(self):
        r = self.reports[1]
        f = r["frames"][0]
        g = f["groups"][1]
        r["exact"] = f["exact"] = g["exact"] = g["preflight"]["exact"] = False
        g["preflight"]["pieces"][2].update(count=1, first=dict(logical_row=1))
        g["timing"] = None
        result = c.analyze(self.reports)
        self.assertFalse(result["exact"])
        self.assertEqual(result["frames"][0]["groups"][1]["reasons"], ["r1.preflight"])
        self.assertEqual(result["frames"][0]["next_group"], 8)

    def test_early_failure(self):
        r = self.reports[2]
        f = r["frames"][1]
        g = f["groups"][0]
        r["exact"] = f["exact"] = g["exact"] = False
        row = g["timing"]["pairs"][0]
        del row["B"]
        row["A"]["changes"][1] = 2
        g["timing"] = dict(exact=False, eligible=False, rejected="A", pairs=[row])
        result = c.analyze(self.reports)
        self.assertFalse(result["exact"])
        self.assertEqual(result["frames"][1]["groups"][0]["reasons"], ["r2.timed_output"])

    def test_reject_broken_evidence(self):
        for what in ("duplicate", "geometry", "type", "summary", "order", "changes", "groups"):
            reports = copy.deepcopy(self.reports)
            f = reports[2]["frames"][1]
            tm = f["groups"][0]["timing"]
            if what == "duplicate":
                reports[1]["rank"] = 3
            if what == "geometry":
                f["pieces"][0] += 1
            if what == "type":
                f["type"] = "gdn_out"
            if what == "summary":
                tm["device"]["wins"] = 0
            if what == "order":
                tm["pairs"][2]["order"] = "BA"
            if what == "changes":
                tm["pairs"][0]["A"]["changes"][0] = 1
            if what == "groups":
                f["groups"][1]["group"] = 1
            with self.subTest(what=what), self.assertRaises(ValueError):
                c.analyze(reports)


if __name__ == "__main__":
    unittest.main()
