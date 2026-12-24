import unittest

import drift172 as d
from serial172 import relative


class Admission(unittest.TestCase):
    def log(self, rows):
        return "\n".join(f"Iteration({i}): {p} context requests, {c} context tokens, "
                         f"{n} generation requests, {g} generation tokens"
                         for i,(p,c,n,g) in enumerate(rows))

    def test_segmentation(self):
        rows=[(1,3,0,0),(2,5,1,2),(0,0,3,5),(1,3,0,0)]
        result=d.split(self.log(rows),1)
        self.assertEqual(result,[rows[:-1]])
        for bad in (self.log(rows[:-1]), self.log(rows).replace("(2)", "(3)"),
                    self.log(rows)+"Iteration(",self.log(rows+rows[-1:])):
            with self.assertRaises(ValueError):
                d.split(bad,1)

    def test_shape_does_not_establish_identity(self):
        rows=[(1,3,0,0),(2,5,1,2)]
        prompts=[[1,2,3],[2,3],[3,4,5]]
        self.assertTrue(d.geometry(rows,prompts,0)["order_compatible"])
        self.assertFalse(d.geometry(rows,[prompts[i] for i in [1,0,2]],0)["order_compatible"])
        with self.assertRaises(ValueError):
            d.geometry(rows,prompts,1)
        with self.assertRaises(ValueError):
            d.geometry(rows,[[0]*8],0)

    def test_first_difference(self):
        self.assertIsNone(d.difference([2],[2]))
        self.assertEqual(d.difference([2],[2,3]),2)
        self.assertEqual(d.difference([4],[9]),1)
        meta=dict(first=1515,size=2,prefill=[(2,7,0,0)])
        a=(meta,[[1],[2,3]],[1,2],"x")
        b=(meta,[[1],[2]],[1,4],"x")
        result=d.compare(1515,a,b)
        self.assertTrue(result["same_prefill"])
        self.assertEqual(result["first_step_difference"],2)
        self.assertEqual(result["differences"],[(1516,2)])
        with self.assertRaises(ValueError):
            d.compare(1515,a,(*b[:3],"y"))

    def test_control_prefix(self):
        self.assertEqual(relative([3],[2],[3]),"candidate")
        self.assertEqual(relative([2],[2],[3]),"native")
        self.assertEqual(relative([1],[2],[3]),"neither")
        self.assertEqual(relative([4,3],[1,2],[1,3]),"different_prefix")
        self.assertEqual(relative([1],[1,2],[1,3]),"ended")
        self.assertEqual(relative([2],[1],[1]),"agreed")
