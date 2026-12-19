import unittest
import wave_cut as w


class TestCut(unittest.TestCase):
    def test_change_in_layout(self):
        warm=dict(rows=[["w",0,1,0]],results=[1])
        common=dict(rows=[["a",100,2,1]],results=[7])
        diff=dict(rows=[["a",100,2,1],["b",0,60,0]],results=[7,None])
        x=w.cut([warm,common,common],[warm,common,diff],100,[2,2])
        self.assertEqual((x["first_layout"],x["prior_aligned_steps"],x["common_members"]),(2,1,1))
        self.assertEqual(x["at_first_layout"][1],
                         dict(prefill=1,context_rows=60,decode=1,decode_rows=2,started=1))

    def test_only_results(self):
        a=dict(rows=[["a",100,1,0]],results=[1])
        b=dict(a,results=[3])
        x=w.cut([a,a],[a,b],100,[1,1])
        self.assertIsNone(x["first_layout"])
        self.assertEqual(x["first_sample_record"],1)

    def test_warmups_and_tail(self):
        a=dict(rows=[],results=[])
        self.assertEqual(w.cut([a,a],[a,a,a],100,[1,1])["prior_aligned_steps"],1)
        self.assertEqual(w.cut([a,a],[a,a,a],100,[1,2])["first_layout"],2)
        with self.assertRaises(ValueError):
            w.cut([a],[a],100,[1,1])
