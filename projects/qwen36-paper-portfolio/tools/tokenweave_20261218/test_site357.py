"""Audit only the candidate package. No framework imports, networking or device."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import zipfile

import build297
import cut356 as cut
import scope357
from test_cold305 import load
from test_intake297 import fixture


class Site(unittest.TestCase):
    def test_isolated_payload(self):
        folder = cut.BASE.with_name(cut.VERSION)
        whl = folder/"wheels"/cut.WHEEL
        lines = (folder/"SHA256SUMS").read_text().splitlines()
        expected = {"src/"+n for n in build297.NAMES} | {"pyproject.toml", "wheels/"+cut.WHEEL}
        self.assertEqual(len(lines), len(expected))
        self.assertEqual({line.split("  ")[1] for line in lines}, expected)
        for line in lines:
            pin, path = line.split("  ")
            self.assertEqual(sha256((folder/path).read_bytes()).hexdigest(), pin)
        raw = {n:(folder/"src"/n).read_bytes() for n in build297.NAMES}
        for path, data in raw.items():
            parent = (cut.BASE/"src"/path).read_bytes()
            if path.endswith("/intake.py"):
                parent = cut.derive(parent).encode()
            elif path.endswith("/__init__.py"):
                parent = parent.replace(b"0.2.2rc4", cut.VERSION.encode())
            self.assertEqual(data, parent)
        with cut.configure(folder):
            hashes = build297.verify(whl, raw, scope357.RC7)
            with tempfile.TemporaryDirectory() as d:
                site = Path(d).resolve()
                with zipfile.ZipFile(whl) as z:
                    for key in hashes:
                        target = site/key
                        target.parent.mkdir(exist_ok=True, parents=True)
                        target.write_bytes(z.read(key))
                build297.site_check(site, hashes)

    def test_refuse_drift(self):
        with self.assertRaises(ValueError):
            cut.derive(cut.render().encode())
        with self.assertRaises(ValueError):
            scope357.stock(Path(__file__))

    def test_replay_labels_and_order(self):
        drain = fixture()._process_input_queue
        modules = (load((cut.BASE/"src/q38_weave/intake.py").read_bytes()), load(cut.render()))
        engines = [(scope357.factory(m, drain), m) for m in modules]
        prefix = [10]*224
        self.assertEqual(scope357.probe(engines, [prefix+[1], prefix+[2]]),
                         [[1,2,1], [1,1,1]])
        self.assertEqual(scope357.probe(engines, [prefix+[1], prefix+[1]]),
                         [[2,2,1], [2,2,1]])


if __name__ == "__main__":
    unittest.main()
