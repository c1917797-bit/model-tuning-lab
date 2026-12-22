"""Synthetic clock checks for the fixed-duration handoff relaxation."""
import unittest
from unittest.mock import patch

import pipeline38 as p
import test_cycle32 as fixture


def handoff(layer, producer=4., work=8.):
    pref = f"{layer}/"
    e = {pref+f"ar2.{j}.end": t for j,t in enumerate((1., 2., producer))}
    e.update({pref+"q.0.start": 3., pref+"q.2.start": 8.,
              pref+"merge_norm.start": 9., pref+"merge_norm.end": 10.,
              pref+"merge_q.end": 11.})
    if layer == 2:
        e.update({"attention.start": 14., "attention.end": 14.+work})
    else:
        e.update({pref+"ba.start": 11., pref+"ba.end": 13.,
                  pref+"gdn.start": 14., pref+"gdn.end": 14.+work})
    return e


class Bounds(unittest.TestCase):
    def test_rank_join_not_sum_of_local_peaks(self):
        def fake(e, _):
            return dict(whole=e[0]), dict(zip(p.CASES, e[1:]))
        ranks = [(20, 19, 13, 12), (19, 18, 18, 15), (18, 18, 17, 16), (18, 17, 16, 15)]
        meta = dict(eligible=8, n=7172, slow_rank=0, slow_rank_ms=dict(whole=20))
        with patch.object(p,"rank",fake):
            out = p.frame(ranks,meta,None)
            self.assertEqual(list(out["saved_ms"].values()), [1,2,4])
            self.assertEqual(list(out["new_critical_physical"].values()), [2,3,4])
            with self.assertRaisesRegex(ValueError,"critical rank"):
                p.frame(ranks,dict(meta,slow_rank=1),None)
            with self.assertRaisesRegex(ValueError,"four rank"):
                p.frame(ranks[:3],meta,None)

    def test_last_piece_and_full_ba(self):
        self.assertEqual(p.edge(handoff(2),2),dict(intact=1.,last_piece=6.,head_first=9.))
        # BA runs once on all rows, after their norm merge. It must finish
        # before any GDN head is credited. A later AR delays both scenarios.
        self.assertEqual(p.edge(handoff(3),3),dict(intact=3.,last_piece=6.,head_first=7.))
        self.assertEqual(p.edge(handoff(3,producer=8.),3),
                         dict(intact=3.,last_piece=3.,head_first=3.))

    def test_work_cap_and_time_order(self):
        self.assertEqual(p.edge(handoff(2,work=.5),2)["head_first"],1.5)
        with self.assertRaisesRegex(ValueError,"handoff"):
            p.edge(handoff(5,producer=9.),5)

    def test_target_scaling_is_conditional(self):
        docs = p.goal36.read_docs()
        goals = p.goal36.summarize(*docs)["diagnostic"]
        rows = [dict(saved_ms=dict(intact=.4,last_piece=1.,head_first=2.))]
        a = p.screen(rows,goals["Q32"])
        b = p.screen(rows,goals["Q64"],s37_ms=docs[2]["paper37"]["pair"]["mean_saved_ms"])
        self.assertNotIn("conditional_s37_gap_s",a)
        self.assertAlmostEqual(b["conditional_s37_gap_s"],42.03370829)
        self.assertEqual(a["scenarios"]["head_first"]["if_repeated_s"],2.04)
        self.assertEqual(b["scenarios"]["head_first"]["if_repeated_s"],8.07)
        self.assertFalse(a["scenarios"]["head_first"]["mean_reaches_trigger"])
        self.assertTrue(b["scenarios"]["head_first"]["mean_reaches_trigger"])
        self.assertFalse(b["scenarios"]["head_first"]["mean_reaches_target"])


class Clocks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture.Cycle.setUpClass()
        cls.e = fixture.Cycle.row["ms"]

    def test_both_pinned_readers(self):
        def read(e,clock):
            measured, after = p.rank(e, clock)
            self.assertGreaterEqual(measured["whole"], after["intact"])
            self.assertGreaterEqual(after["intact"], after["last_piece"])
            self.assertGreaterEqual(after["last_piece"], after["head_first"])
            return after
        q32 = read(self.e, p.b.c.cycle32.summarize)
        # A VTC fallback does not fabricate a zero-duration consumer.
        e = dict(self.e)
        del e["4/vtc.start"], e["4/vtc.end"]
        clock = p.b.z.readers()[1]
        self.assertEqual(q32, read(e,clock))
        del e["4/ar2.2.end"]
        with self.assertRaisesRegex(RuntimeError,"missing"):
            p.rank(e,clock)


if __name__ == "__main__":
    unittest.main()
