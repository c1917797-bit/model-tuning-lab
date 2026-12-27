import unittest
from trace271 import estimate,possible


class PrefixBudget(unittest.TestCase):
    def test_positions(self):
        lengths=[896+250]*32
        f={"prefill":[(1,250,0,0),(16,4000,1,2),(15,3750,17,34)],"gap":896*32}
        p=estimate(lengths,f)
        self.assertEqual(p[0],(1,0,250,250))
        self.assertEqual(p[20],(3,784,1034,3784))
        for bad in (dict(f,gap=0),dict(f,prefill=f["prefill"][:2]),
                    dict(f,prefill=[(1,240,0,0)]+f["prefill"][1:])):
            with self.assertRaises(ValueError):
                estimate(lengths,bad)

    def test_mixed_guard(self):
        self.assertTrue(possible((29,7908,1,2)))
        self.assertFalse(possible((16,4734,1,2)))
        self.assertFalse(possible((15,3818,17,34)))
        self.assertFalse(possible((29,7909,1,2)))
        self.assertFalse(possible((1,7168,0,0)))
        self.assertFalse(possible((29,8064,1,2)))
