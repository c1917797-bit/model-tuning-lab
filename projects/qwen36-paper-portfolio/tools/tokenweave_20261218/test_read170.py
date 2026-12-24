from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import read170 as replay


class Receipts(unittest.TestCase):
    def test_exact_membership(self):
        with TemporaryDirectory() as d:
            root=Path(d)
            names=["A.log","B.log","plan.json","A.score.json","B.score.json","compare.json",
                   "a.evidence","b.evidence"]
            listing=root/"results.sha256"
            lines=[]
            for name in names:
                f=root/name
                f.write_text(name)
                lines.append(replay.digest(f)+"  "+name+"\n")
            listing.write_text("".join(lines))
            owners=["a","b"]
            self.assertEqual(replay.manifest(root,owners),replay.digest(listing))
            for invalid in (["a","a"],["a","../b"]):
                with self.assertRaises(ValueError):
                    replay.manifest(root,invalid)
            for bad in (lines[:-1],lines+[lines[0]],lines[1:]+[lines[-1]]):
                listing.write_text("".join(bad))
                with self.assertRaises(ValueError):
                    replay.manifest(root,owners)
            listing.write_text("".join(lines))
            (root/"a.evidence").write_text("tampered")
            with self.assertRaises(ValueError):
                replay.manifest(root,owners)
