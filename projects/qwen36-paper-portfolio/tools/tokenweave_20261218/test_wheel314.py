"""Enforce self-contained distribution boundaries on the archived RC3."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import zipfile

import build297
import build306
from cold305 import derive

PROJECT=build297.PROJECT
PKG=PROJECT/"candidates/0.2.2rc3"
PREV=PROJECT/"candidates/0.2.2rc2"
SHA="9a7cf568a6c6fb4bb5efa0f0625ef1ef157a76863499c74f576a1e3f8e65ebb8"


class Wheel(unittest.TestCase):
    def test_self_contained(self):
        manifest={}
        for line in (PKG/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
            h,n=line.split("  ")
            self.assertNotIn(n,manifest)
            manifest[n]=h
        wheel=PKG/"wheels"/build306.WHEEL
        self.assertEqual(set(manifest),{"pyproject.toml","wheels/"+wheel.name}|
                         {"src/"+n for n in build297.NAMES})
        for n,h in manifest.items():
            self.assertEqual(sha256((PKG/n).read_bytes()).hexdigest(),h)
        raw={n:(PKG/"src"/n).read_bytes() for n in build297.NAMES}
        for path,body in raw.items():
            old=(PREV/"src"/path).read_bytes()
            if path.endswith("/intake.py"):
                old=derive(old)
            if path.endswith("/__init__.py"):
                old=old.replace(b"0.2.2rc2",b"0.2.2rc3")
            self.assertEqual(body,old)
            self.assertNotIn(b"Q311_TRACE",body)
            self.assertNotIn(b"q311_pair",body)
        with build306.configure(PKG):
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
