import math
import unittest
import q32free27
import span32 as s


class Observer(unittest.TestCase):
    def test_instrumentation(self):
        src=s.render(q32free27.render("1"*64))
        self.assertIn(b"Attention.forward=prior",src)
        self.assertNotIn(b'import tw_lean',src)
        self.assertIn(b'_span32',src)
        self.assertNotIn(b'Q38_WEAVE_MODE',src)

    def test_critical(self):
        a=[[i*v for i in range(16)] for v in (1,1,2,1)]
        x=s.summarize(a)
        self.assertEqual((x["critical"],x["max_ms"],x["median_cycle_ms"]),(2,30,2))
        for bad in (a[:-1],[a[0][:-1],*a[1:]],[[0]*16,*a[1:]],[[0]+[math.inf]*15,*a[1:]]):
            with self.assertRaises(Exception):
                s.summarize(bad)

    def test_boundaries(self):
        self.assertEqual(s.STEPS,tuple(range(4,65,4)))
        self.assertEqual(len(s.LAYERS),16)
