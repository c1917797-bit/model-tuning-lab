import unittest
from catalog57 import profile


class Limits(unittest.TestCase):
    def bound(self, *lengths):
        spec=dict(task="X",first_ordinal=24,count=len(lengths))
        rows=[dict(ordinal=i+24,task="X",prompt_tokens=v) for i,v in enumerate(lengths)]
        return profile(spec,rows)

    def test_exact_threshold(self):
        self.assertEqual(self.bound(655,7166),[7168])
        self.assertEqual(self.bound(7165,500),[7167])

    def test_split_final_partial(self):
        self.assertEqual(self.bound(*([64]*32+[8192])),[31*66,0])
        self.assertEqual(self.bound(8192),[0])

    def test_bad_length(self):
        for x in (0,-1,True,"1"):
            with self.assertRaises(ValueError):
                self.bound(2,x)

    def test_permutation(self):
        with self.assertRaises(ValueError):
            profile(dict(task="X",first_ordinal=0,count=1),
                    [dict(ordinal=1,task="X",prompt_tokens=2)])
