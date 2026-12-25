import unittest
from itertools import product
from align192 import compatible, retirement
from wave183 import compatible as original


class PacketAlignment(unittest.TestCase):
    def setUp(self):
        self.p=[1]*897

    def rows(self,volumes):
        return [(i,1,c,0,0) for i,c in enumerate([*volumes,1])]

    def test_retirement_only(self):
        body=dict(prompt=[self.p],max_tokens=1,ignore_eos=True)
        rows=self.rows([897])
        self.assertEqual(retirement(rows,[[self.p]],897,body)[1],[0])
        with self.assertRaises(ValueError):
            retirement(rows,[[self.p]],897,dict(body,prompt=[[2]*897]))
        with self.assertRaises(ValueError):
            retirement(rows[:-1]+[(1,1,2,0,0)],[[self.p]],897,body)
        with self.assertRaises(ValueError):
            retirement(rows,[[self.p]],897,dict(body,max_tokens=2))

    def test_multiple_blocks_and_same_packet_ceiling(self):
        p=[4]*1793
        self.assertEqual(compatible(self.rows([1794,1]),[[p,p],[p]],1)[1],[1792,1792])
        with self.assertRaises(ValueError):
            compatible(self.rows([2]),[[p,p]],1)
        with self.assertRaises(ValueError):
            compatible(self.rows([1794]),[[p,[3]*1793]],1)
        # Reusing a final complete block would leave no token to compute.
        with self.assertRaises(ValueError):
            compatible(self.rows([896]),[[p[:896],p[:896]]],1)

    def test_limit_is_not_ambiguity(self):
        packets=[[self.p]*4]*8
        rows=self.rows([3588]+[4]*7)
        with self.assertRaisesRegex(ValueError,"ambiguous search"):
            original(rows,packets,1)
        self.assertEqual(compatible(rows,packets,1)[1],[0]+[3584]*7)

    def test_nonunique_paths_merging_at_same_volume(self):
        rows=self.rows([897,1,896,1])
        for fn in (compatible,original):
            with self.assertRaisesRegex(ValueError,"no unique"):
                fn(rows,[[self.p]]*3,1)

    def test_small_search_matches_exhaustive(self):
        packets=[[self.p],[self.p],[self.p]]
        for choices in product((1,896,897),repeat=3):
            rows=self.rows([897,*choices])
            try:
                ref=original(rows,packets,1)
            except ValueError:
                with self.assertRaises(ValueError):
                    compatible(rows,packets,1)
            else:
                self.assertEqual(compatible(rows,packets,1),ref)

    def test_mixed_step_cannot_start_packet(self):
        rows=[(0,1,897,0,0),(1,1,1,1,2),(2,1,1,0,0)]
        with self.assertRaises(ValueError):
            compatible(rows,[[self.p]]*2,1)
