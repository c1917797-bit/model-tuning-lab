"""S123 tests isolate physical allocation and state equality."""
import unittest
import read123 as r


def row(page, step=42):
    return dict(step=step, layout="test", mode="NONE", page=128, replay=0,
                active_bytes=128, metadata_groups=[], channels=2560,
                sequence=[[[page,page+1],2]], slots=str(page),
                states=[[i,f,1,"f"*64] for i,f in r.KEYS])


class Compare(unittest.TestCase):
    def test_address_changes_only(self):
        counts,first={},{}
        r.score([row(1),row(10),row(13)],3,{42},counts,first)
        self.assertEqual(len(counts),3)
        for group in counts.values():
            self.assertEqual(group["checked"],128)
            self.assertEqual(group["active_ssm"],48)
            self.assertEqual(group["active_k"],16)
            self.assertEqual(group["diff"],0)
        self.assertFalse(first)

    def test_refuse_depth_drift(self):
        b=row(2)
        b["sequence"][0][1]=1
        with self.assertRaises(ValueError):
            r.score([row(1),row(10),b],2,{42},{},{})

    def test_single_digest(self):
        b=row(2)
        b["states"][4][3]="0"*64
        counts,first={},{}
        r.score([row(1),row(10),b],2,{42},counts,first)
        self.assertEqual(first["A60_B123"],(42,2,2,"ssm","HHK"))
        self.assertEqual(counts["B109_B123"]["diff_mode_HHK"],1)
        self.assertEqual(counts["A60_B109"]["diff"],0)

    def test_order_and_truncation(self):
        for i in [3,-1]:
            b=row(12)
            if i>=0:
                b["states"][i][1]="k"
            else:
                b["states"].pop()
            with self.assertRaises(ValueError):
                r.score([row(1),row(10),b],0,set(),{},{})


if __name__=="__main__":
    unittest.main()
