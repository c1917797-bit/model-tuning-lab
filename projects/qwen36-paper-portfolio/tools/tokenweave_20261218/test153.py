import unittest

from timeline153 import assign, compare, fc


class NativeHypothesis(unittest.TestCase):
    def setUp(self):
        # Existence of prefill residuals makes total // length an invalid start estimate.
        self.frames=[[1,7,0,0],[2,5,0,0],[2,4,0,0],[1,4,1,2],[0,0,2,4],[0,0,1,1]]
        self.widths={"a":[1,2,2],"b":[1,2,1]}

    def test_overlap(self):
        self.assertEqual(assign(self.frames,self.widths,["a","b"],10),{"a":2,"b":3})

    def test_reject_shift(self):
        with self.assertRaises(ValueError):
            assign(self.frames,self.widths,["b","a"],10)

    def test_missing(self):
        with self.assertRaises(ValueError):
            assign(self.frames[:-1],self.widths,["a","b"],10)
        with self.assertRaises(ValueError):
            assign(self.frames,self.widths,["a","a"],10)

    def test_diff(self):
        a={k:dict(ids=[1]*512,widths=[1]*512,request=k) for k in fc.KEYS}
        b={k:dict(v) for k,v in a.items()}
        b["request-01"]["ids"]=[2]+[1]*511
        self.assertEqual(compare(a,b)["first"],{"request-01":1})
        b["request-01"]["request"]="changed"
        with self.assertRaises(ValueError):
            compare(a,b)
