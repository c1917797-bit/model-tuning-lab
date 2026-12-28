"""Enforce self-contained distribution boundaries on the archived RC6."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import zipfile

import build297
import build324
from wave324 import gate

PROJECT=build297.PROJECT
PKG=PROJECT/"candidates/0.2.2rc6"
PREV=PROJECT/"candidates/0.2.2rc4"
SHA="3629c6f8d6dcf0d7978e5c4c0ae294adcea58f786ba05a4fd5874d470eb80724"


class Wheel(unittest.TestCase):
    def test_prefill_boundaries(self):
        import ast
        root=PKG/"src/q38_weave"
        def predicate(src, match):
            tree=ast.parse((root/src).read_bytes())
            node,=[n.test for n in ast.walk(tree) if isinstance(n,ast.If) and match in ast.unparse(n.test)]
            return compile(ast.Expression(node),src,"eval")
        forward=predicate("tw_live.py","max((int(q[i + 1]")
        gdn=predicate("vtc22.py","896 for n in amounts")
        from itertools import accumulate
        for seq,expected in (([2,895],True),([2,896],False),([2,8062],False),([2]+[270]*29,True)):
            env=dict(q=list(accumulate(seq,initial=0)),count=len(seq),pre=len(seq)-1,
                     amounts=dict(enumerate(seq)),spec=True)
            self.assertEqual(eval(forward,env),expected)
            self.assertEqual(eval(gdn,env),expected)


    def test_self_contained(self):
        manifest={}
        for line in (PKG/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
            h,n=line.split("  ")
            self.assertNotIn(n,manifest)
            manifest[n]=h
        wheel=PKG/"wheels"/build324.WHEEL
        self.assertEqual(set(manifest),{"pyproject.toml","wheels/"+wheel.name}|
                         {"src/"+n for n in build297.NAMES})
        for n,h in manifest.items():
            self.assertEqual(sha256((PKG/n).read_bytes()).hexdigest(),h)
        raw={n:(PKG/"src"/n).read_bytes() for n in build297.NAMES}
        prev=gate({n:(PREV/"src"/n).read_bytes() for n in build297.NAMES})
        for path,body in raw.items():
            old=prev[path]
            if path.endswith("/__init__.py"):
                old=old.replace(b"0.2.2rc4",b"0.2.2rc6")
            self.assertEqual(body,old)
            self.assertNotIn(b"Q311_TRACE",body)
            self.assertNotIn(b"Q315_ROUTE",body)
            self.assertNotIn(b"q315_route",body)
            self.assertNotIn(b"q311_pair",body)
        with build324.configure(PKG):
            hashes=build297.verify(wheel,raw,SHA)
            with tempfile.TemporaryDirectory() as d:
                site=Path(d).resolve()
                with zipfile.ZipFile(wheel) as z:
                    for key in hashes:
                        target=site/key
                        target.parent.mkdir(exist_ok=True,parents=True)
                        target.write_bytes(z.read(key))
                build297.site_check(site,hashes)
                (site/"q311_pair.py").touch()
                with self.assertRaises(ValueError):
                    build297.site_check(site,hashes)


if __name__=="__main__":
    unittest.main()
