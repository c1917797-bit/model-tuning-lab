"""Grouped and contiguous placements must both verify the original chain."""
import unittest
import join25 as s
import test_hyper24 as fixture
import test_xy23 as layout_fixture


class Replay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        layout_fixture.Selection.setUpClass.__func__(cls)

    def setUp(self):
        layout_fixture.Selection.setUp(self)
        self.cfg=s.plan(None)[0]

    def test_plan_and_chain(self):
        self.assertEqual([v["view_count"] for v in self.cfg["grid"].values()],[9,3,6,6])
        self.assertEqual(len(set(self.cfg["variant_sha256"].values())),3)
        data,_,_=fixture.Replay.prepare(self,7184)
        info=s.test_frame(*data[:-1])
        info.update(step=17,layer=3,rows=7184)
        self.assertTrue(info["complete"])
        self.assertIsNone(info["terminal"])
        report=s.summarize(self.cfg,s.FRAMES[0],[info]*4)
        self.assertEqual(set(report["clear"]),{"B","C"})
        self.assertEqual(set(report["pairs"]),{"B_vs_A","B_vs_C","C_vs_A"})
        info["samples"][2]["values"]["C"]["failed"]=[["norm2"]]
        with self.assertRaisesRegex(RuntimeError,"invalid burst"):
            s.summarize(self.cfg,s.FRAMES[0],[info]*4)

    def test_no_relaxation(self):
        pair=dict(promising=True,peak_bytes_saved=0,wall=dict(paired_ms_saved=.261),
                  device=dict(paired_ms_saved=.261))
        self.assertTrue(s.worth(pair))
        for bad in (dict(peak_bytes_saved=-1),dict(promising=False),
                    dict(wall=dict(paired_ms_saved=.260)),dict(device=dict(paired_ms_saved=.260))):
            self.assertFalse(s.worth(dict(pair,**bad)))
