"""Synthetic filters for selecting future anchors from sealed observations."""
import unittest
import prefix23


class Controls(unittest.TestCase):
    def setUp(self):
        self.pairs={tag:{"requests":{}} for tag in ("AB","AR","BR")}
        self.decode={}
        for i in range(7):
            key=str(i)
            pos=list(range(8)) if i<2 else []
            self.pairs["AB"]["requests"][key]=dict(
                same_all_chunks=True,same_all_physical=not pos,
                first_input_difference=dict(same=dict(through_history=False,current_physical=True),
                                             pos=0,input_diff_ranks=[1]) if pos else None,
                input_positions_same_through_chunks=pos,input_positions=pos,output_first_diff=371)
            self.pairs["AR"]["requests"][key]={"input_positions_same_through_chunks":pos}
            self.pairs["BR"]["requests"][key]={"input_positions":[]}
            if i>=4:
                self.decode[key]=dict(first_difference=371,same_logits=True,same_hidden=True,
                                      first_context_shape_difference=1,changes={})

    def test_equal_current_frame_is_not_equal_history(self):
        d=prefix23.witnesses(self.pairs,self.decode)
        self.assertTrue(d["0"]["same_current_placement"])
        self.assertFalse(d["0"]["same_physical"])
        self.assertEqual(d["4"]["first_different_output"],371)
        self.assertTrue(d["4"]["same_first_logits"])

    def test_reject_replay_mismatch(self):
        self.pairs["BR"]["requests"]["0"]["input_positions"]=[0]
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            prefix23.witnesses(self.pairs,self.decode)

    def test_reject_uncorroborated_event(self):
        self.decode["4"]["first_difference"]=100
        with self.assertRaises((ValueError,RuntimeError,AssertionError)):
            prefix23.witnesses(self.pairs,self.decode)
