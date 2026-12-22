"""CPU fixtures for the chronological S62 cache comparison. No device access."""
from types import SimpleNamespace as NS
import unittest

import cache41
import state62


def fixture():
    x = NS(arm={"layout":[[("prompt", 32768, 2, 1)]]*2})
    point = cache41.Point("batch", "FULL", (1,), bytes(32*len(cache41.LAYERS)))
    return x, dict(ranks=[[point, point] for _ in range(4)])


class FirstLayer(unittest.TestCase):
    def setUp(self):
        self.a, self.left = fixture()
        self.b, self.right = fixture()

    def compare(self):
        return state62.first_by_layer(self.a,self.b,self.left,self.right)

    def difference(self,rank,step,offset):
        run=self.right["ranks"][rank]
        val=bytearray(run[step].states)
        val[32*offset] ^= 16
        run[step]=run[step]._replace(states=bytes(val))

    def test_exact(self):
        self.assertIsNone(self.compare())

    def test_layer_before_rank(self):
        self.difference(0,0,66)
        self.difference(3,0,6)
        self.difference(2,0,6)
        self.difference(1,1,1)
        self.assertEqual(self.compare(),dict(step=1,field="k",layer=3,ranks=[2,3],
                                             requests=1,query_rows=2,mode="FULL",
                                             batch_digest=True))

    def test_do_not_align_past_geometry(self):
        self.b.arm["layout"][0]=[("different",32768,2,1)]
        self.difference(0,0,1)
        self.assertEqual(self.compare(),dict(step=1,field="layout"))

    def test_depth_precedes_digest(self):
        p=self.right["ranks"][3]
        p[1]=p[1]._replace(depths=(2,))
        self.difference(0,1,0)
        self.assertEqual(self.compare(),dict(step=2,field="metadata"))

    def test_length(self):
        self.a.arm["layout"].pop()
        self.assertEqual(self.compare(),dict(step=2,field="length"))


if __name__=="__main__":
    unittest.main()
