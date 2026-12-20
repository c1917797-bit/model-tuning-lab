import unittest
import tri_tree22 as t


class Coverage(unittest.TestCase):
    def test_sensitivity(self):
        n,k=7200,2304
        scope={"reference":t.tw_stream}
        exec(t.tri21_flow.LAYOUT,scope)
        order,_=scope["permutations"](n,k)
        self.assertEqual(t.compare(n,order,k),(0,0))
        order[0],order[k//12]=order[k//12],order[0]
        self.assertEqual(t.compare(n,order,k),(2,0))
        order[1]=order[0]
        with self.assertRaises(ValueError):
            t.compare(n,order,k)

    def test_uneven(self):
        p=t.boundaries(7312)
        self.assertEqual(p[1],3119808)
        self.assertEqual(p[-1],7312*5120)
        row,offset=divmod(p[1],5120)
        self.assertEqual(t.signature(row,p),(0,offset))
        self.assertEqual(t.signature(row+1,p),(1,5120))
