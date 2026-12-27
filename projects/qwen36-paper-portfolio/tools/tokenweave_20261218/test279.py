from pathlib import Path
import tempfile
import json
import unittest

from audit279 import changes, order


class Comparison(unittest.TestCase):
    def test_exact_and_early_end(self):
        a={1:([1,3],"stop"),2:([2],"stop")}
        b={1:([1,3],"stop"),2:([2,4],"stop")}
        z=changes(a,b,[1,2])
        self.assertEqual((z["different"],z["exact"]),([2],1))
        self.assertEqual([x["first"] for x in z["examples"]],[None,2])

    def test_order(self):
        with tempfile.TemporaryDirectory() as base:
            root=Path(base)
            for name,key in [("batch-00001","x"),("retirement-barrier","y")]:
                (root/name).mkdir()
                (root/name/"HTTP.json").write_text(json.dumps({"rid":key}))
            hold="setting pause state to PAUSED_ALL"
            go="setting pause state to UNPAUSED"
            lines=[hold,"Added request cmpl-x-0-12345678.","Added request cmpl-x-1-12345678.",go,
                   hold,"Added request cmpl-y-0-abcdef01.",go]
            order("\n".join(lines),root,[2,1])
            for i,j in [(0,1),(1,2),(2,3),(3,4),(2,5)]:
                bad=lines[:]
                bad[i],bad[j]=bad[j],bad[i]
                with self.assertRaises((ValueError,RuntimeError,AssertionError)):
                    order("\n".join(bad),root,[2,1])


if __name__=="__main__":
    unittest.main()
