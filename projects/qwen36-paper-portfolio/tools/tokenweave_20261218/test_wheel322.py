"""Enforce self-contained distribution boundaries on the archived RC5."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import zipfile

import build297
import build322
from wave322 import derive

PROJECT=build297.PROJECT
PKG=PROJECT/"candidates/0.2.2rc5"
PREV=PROJECT/"candidates/0.2.2rc4"
SHA="4afa56564b52f967ae355c5b19224b6e158a2e0f63a96f28762224c31245632a"


class Wheel(unittest.TestCase):
    def test_self_contained(self):
        manifest={}
        for line in (PKG/"SHA256SUMS").read_text(encoding="utf-8").splitlines():
            h,n=line.split("  ")
            self.assertNotIn(n,manifest)
            manifest[n]=h
        wheel=PKG/"wheels"/build322.WHEEL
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
                old=old.replace(b"0.2.2rc4",b"0.2.2rc5")
            self.assertEqual(body,old)
            self.assertNotIn(b"Q311_TRACE",body)
            self.assertNotIn(b"Q315_ROUTE",body)
            self.assertNotIn(b"q315_route",body)
            self.assertNotIn(b"q311_pair",body)
        with build322.configure(PKG):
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
