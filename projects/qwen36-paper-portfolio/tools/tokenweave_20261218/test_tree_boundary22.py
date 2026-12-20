"""Independent arithmetic checks. No device or capture IO."""
import unittest
import tree_boundary22 as b


class Geometry(unittest.TestCase):
    def test_alignment(self):
        for n in range(7168,8065):
            for unit in (64,128):
                p=b.cuts(n,unit)
                self.assertEqual(len(set(p)),13)
                self.assertEqual(list(p),sorted(p))
                self.assertEqual(p[::3],tuple(j*n*1280 for j in range(5)))
                self.assertTrue(all(x%unit==0 for x in p))

    def test_distinguish(self):
        for n in (7184,7200,7218,7314,7722):
            for unit in (64,128):
                self.assertEqual(b.cuts(n,unit),b.model.boundaries(n))
        for unit,idx,d in ((64,(1,4,7,10),-64),(128,(2,5,8,11),128)):
            x=b.model.boundaries(7312)
            y=b.cuts(7312,unit)
            self.assertEqual({i:y[i]-v for i,v in enumerate(x) if y[i]!=v},
                             {i:d for i in idx})
