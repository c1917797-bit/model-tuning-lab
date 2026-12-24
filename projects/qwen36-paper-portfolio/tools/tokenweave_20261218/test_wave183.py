import unittest

from wave183 import partition,compatible


class Packets(unittest.TestCase):
    def setUp(self):
        self.rows=[(0,1,6,0,0),(1,3,7,0,0),(2,2,9,3,6),(3,0,0,2,4),
                   (4,1,7,0,0),(5,0,0,1,1),(6,1,6,0,0)]

    def test_prefill_before_decode(self):
        groups=partition(self.rows,[22,7],6)
        self.assertEqual(list(map(len,groups)),[4,2])
        self.assertEqual(groups[0][1],(3,7,0,0))

    def test_no_guessing(self):
        for v in ([4,18,7],[20,9],[22,6],[23,7],[22]):
            with self.assertRaises(ValueError):
                partition(self.rows,v,6)
        for rows in (self.rows[:-1],self.rows[1:],self.rows+[(7,0,0,1,1)]):
            with self.assertRaises(ValueError):
                partition(rows,[22,7],6)

    def test_exact_prior_prefix_required(self):
        rows=[(0,1,897,0,0),(1,0,0,1,1),(2,1,2,0,0),(3,1,5,0,0)]
        a=[6]*897
        b=[6]*896+[7,8]
        groups,gaps=compatible(rows,[[a],[b]],5)
        self.assertEqual(gaps,[0,896])
        b[13]=9
        with self.assertRaises(ValueError):
            compatible(rows,[[a],[b]],5)

    def test_shared_prefix_does_not_imply_hit(self):
        rows=[(0,1,897,0,0),(1,0,0,1,2),(2,1,897,0,0),(3,1,5,0,0)]
        a=[6]*897
        self.assertEqual(compatible(rows,[[a],[a]],5)[1],[0,0])
