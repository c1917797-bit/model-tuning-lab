import ast
import tempfile
import unittest
from pathlib import Path
import xy_tile30 as search


class Tiling(unittest.TestCase):
    def test_orders_and_binding(self):
        for label, src in search.variants():
            tree=ast.parse(src)
            bm,bn,bk=ast.literal_eval(tree.body[4].value)
            self.assertEqual((bm,bn,bk),search.TILES[label])
            self.assertEqual(sum(v==256 for v in (bm,bn,bk)),1)
            for m,n in ((2346,4096),(2610,3584),(2304,3584)):
                nm=(m+bm-1)//bm
                nn=n//bn
                self.assertEqual(0,5120%bk)
                self.assertEqual(0,n%bn)
                seen=set()
                for pid in range(nm*nn):
                    start=pid//(4*nn)*4
                    span=min(nm-start,4)
                    rem=pid%(4*nn)
                    seen.add((start+rem%span,rem//span))
                self.assertEqual(seen,{(i,j) for i in range(nm) for j in range(nn)})

    def test_exclusive(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)/"plan"
            self.assertEqual(len(set(search.build(root).values())),3)
            with self.assertRaises(FileExistsError):
                search.build(root)
