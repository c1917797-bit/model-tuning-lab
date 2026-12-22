import tempfile
import unittest
from pathlib import Path
from xy_prepare30 import prepare
from xy_evaluate30 import SHAPES,campaign,make_case


class Cases(unittest.TestCase):
    def test_isolation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/'sources'
            hashes=prepare(root)
            self.assertEqual(len(set(hashes.values())),4)
            for name in hashes:
                self.assertEqual(list((root/name).iterdir()),[root/name/'xy_linear30.py'])
            with self.assertRaises(FileExistsError):
                prepare(root)

    def test_gemm_tiles(self):
        for m,k,n in (*SHAPES,(1,4096,4096),(4096,3584,3584),(1801,5120,3584)):
            self.assertEqual((k%64,n%128),(0,0))
            nm,nn=(m+127)//128,n//128
            for g in (1,4,8):
                out=set()
                for pid in range(nm*nn):
                    first=pid//(g*nn)*g
                    span=min(nm-first,g)
                    inner=pid%(g*nn)
                    out.add((first+inner%span,inner//span))
                self.assertEqual(out,{(i,j) for i in range(nm) for j in range(nn)})

    def test_protocol(self):
        c=campaign([make_case(*s,130.) for s in SHAPES])
        self.assertEqual(c['dsl'],'triton')
        for s,(m,k,n) in zip(c['cases'],SHAPES):
            self.assertEqual(s['input_shape'],[[m,k],[n,k]])
            self.assertEqual(s['target_us'],100.)
            self.assertEqual(s['dtype'],['bfloat16']*2)


if __name__=='__main__':
    unittest.main()
