import tempfile
import unittest
from pathlib import Path
import xy_tilepair30 as pairs

class Expanded(unittest.TestCase):
    def test_paired(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"plan"
            hashes=pairs.build(root)
            self.assertEqual(len(set(hashes.values())),3)
            for tag,(bm,bn,bk) in pairs.PAIRS.items():
                self.assertEqual(sum(v==256 for v in (bm,bn,bk)),2)
                src=(root/tag/"xy_linear30.py").read_text()
                self.assertIn(f"TILE = {(bm,bn,bk)}",src)
                self.assertIn("GROUP = 4",src)
                for m,n in ((2346,4096),(2610,3584),(2304,3584)):
                    nm=(m+bm-1)//bm
                    nn=n//bn
                    self.assertEqual((5120%bk,n%bn),(0,0))
                    seen=set()
                    for pid in range(nm*nn):
                        start=pid//(4*nn)*4
                        span=min(nm-start,4)
                        rem=pid%(4*nn)
                        seen.add((start+rem%span,rem//span))
                    self.assertEqual(len(seen),nm*nn)
                    self.assertTrue(all(i<nm and j<nn for i,j in seen))
