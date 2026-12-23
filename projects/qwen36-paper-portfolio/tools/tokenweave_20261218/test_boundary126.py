import unittest
import boundary126 as b


def records():
    return {name:dict(prefix="p",frame=dict(rows=[[None,None,n] for n in [2]*12+[1]]),
             cache=dict(layout="x",mode="NONE",replay=0,page=128,active_bytes=1,channels=1,
                        metadata_groups=[],sequence=[],states=[[i,k,1,"f"*64] for i,k in b.r.FIELDS]))
            for name in b.ARMS}


class Boundary(unittest.TestCase):
    def test_tied_fields_and_equal(self):
        rows=records()
        for j in (32,33,34):
            rows["B126"]["cache"]["states"][j][-1]="e"*64
        result=b.compare(rows)
        self.assertEqual(result["first"]["B123_B126"],dict(layer=16,fields=["ssm","conv"]))
        self.assertIsNone(result["first"]["A69_R72"])

    def test_reject_different_prefix(self):
        rows=records()
        rows["A69"]["prefix"]="q"
        with self.assertRaises(ValueError):
            b.compare(rows)


if __name__=="__main__":
    unittest.main()
