import unittest
from tw_partition import WIDTH, cuts, rows


class Stripe(unittest.TestCase):
    def test_bijection_and_zones(self):
        for n in (7184,7200):
            # Synthetic boundaries. Test complete rows rather than a real HCCL assumption.
            b=[i*n*WIDTH//12 for i in range(13)]
            for k in cuts(n):
                idx=rows(n,k,b)
                self.assertEqual(sorted(idx),list(range(n)))
                band=idx[:k] if k%12==0 else idx[k:]
                w=len(band)//12
                for j in range(12):
                    self.assertTrue(all(b[j]<=t*WIDTH and (t+1)*WIDTH<=b[j+1]
                                        for t in band[j*w:(j+1)*w]))
                self.assertEqual(len(set(idx)),n)

    def test_reject(self):
        b=[i*600*WIDTH for i in range(13)]
        with self.assertRaises(RuntimeError):
            rows(7200,3664,b)
        with self.assertRaises(RuntimeError):
            rows(7200,3600,b[:-1])
        b[1]=100
        with self.assertRaises(RuntimeError):
            rows(7200,3600,b)
        self.assertEqual(cuts(7184),[3656,3720,3848,4104])
        self.assertEqual(cuts(7200),[3600,3792])


if __name__=="__main__":
    unittest.main()
