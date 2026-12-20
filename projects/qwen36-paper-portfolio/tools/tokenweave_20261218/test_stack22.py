from hashlib import sha256
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import stack22 as stack
import stack22_coverage as coverage


class TestStack(unittest.TestCase):
    def sides(self):
        manifest=stack.MANIFEST
        a={manifest:b"alt", "tw_lean.py":b"pieces", "tw_live.py":b"def f():\n    input_checks=len(inputs)\n    cache={}\n", "tw_stream.py":b"same"}
        b={manifest:b"{}", "tw_lean.py":b"cat", "tw_live.py":b"old",
           "tw_stream.py":b"same", "vtc22.py":Path(stack.vtc.__file__).with_name("vtc22b.py").read_bytes()}
        return a,b

    def test_isolated(self):
        a,b=self.sides()
        with patch.object(stack,"ALT",stack.sha(a[stack.MANIFEST])), patch.object(stack,"VTC",stack.sha(b[stack.MANIFEST])):
            d=stack.compose(a,b)
            self.assertEqual(d["tw_lean.py"],a["tw_lean.py"])
            self.assertEqual(d["vtc22.py"],b["vtc22.py"])
            self.assertEqual(d["tw_live.py"].count(b"direct.register("),1)
            self.assertIn(b"input_checks=",d["tw_live.py"])
            self.assertEqual(b["tw_live.py"],b"old")
            manifest=json.loads(d.pop(stack.MANIFEST))
            self.assertEqual(manifest["files"],{k:sha256(src).hexdigest() for k,src in d.items()})
            b["tw_stream.py"]=b"different"
            with self.assertRaises(ValueError):
                stack.compose(a,b)

    def test_fails_closed(self):
        a,b=self.sides()
        with self.assertRaises(ValueError):
            stack.compose(a,b)
        with patch.object(stack,"ALT",stack.sha(a[stack.MANIFEST])), patch.object(stack,"VTC",stack.sha(b[stack.MANIFEST])):
            for f in ("vtc22.py","tw_live.py"):
                with self.subTest(f=f),self.assertRaises(ValueError):
                    if f=="vtc22.py":
                        stack.compose(a,dict(b,**{f:b"modified"}))
                    else:
                        stack.compose(dict(a,**{f:b"    cache={}"}),b)

    def test_coverage_binding(self):
        self.assertEqual(coverage.SITE["vtc22.py"],stack.vtc.NEW)
        self.assertEqual(coverage.SITE["tw_lean.py"],stack.alt.CANDIDATE)
        self.assertNotEqual(coverage.SITE["tw_live.py"],coverage.base.SITE["tw_live.py"])


if __name__=="__main__":
    unittest.main()
