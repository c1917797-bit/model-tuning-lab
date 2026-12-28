"""Source and installation boundaries of the 0.2.3rc1 experiment only."""
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
import zipfile

import build365 as candidate


PIN = "f59c491e343ec1e8ced7b5b32bb59b14de4252b562256b20eea54bcd402c3a70"
ARCHIVE = candidate.base.PROJECT/"candidates"/candidate.VERSION
SOURCE = candidate.HERE/"burst365.py"


class Build365(unittest.TestCase):
    def test_only_intake_and_registration_changed(self):
        raw = candidate.sources(SOURCE)
        with zipfile.ZipFile(candidate.PARENT) as parent:
            for name in sorted(raw):
                if name == "q38_weave/intake.py":
                    self.assertEqual(raw[name], SOURCE.read_bytes().replace(b"\r\n", b"\n"))
                elif name == "q38_weave/__init__.py":
                    marker = (b"    from . import intake\n    intake.register()\n"
                              b"    from vllm_ascend.worker.worker import NPUWorker")
                    self.assertEqual(raw[name].count(marker), 1)
                    restored = raw[name].replace(marker, marker.split(b"\n")[-1]).replace(
                        b"q38_weave 0.2.3rc1 ", b"q38_weave 0.2.0 ")
                    self.assertEqual(restored, parent.read(name))
                else:
                    self.assertEqual(raw[name], parent.read(name))

    def test_archive_binding(self):
        raw = candidate.sources(SOURCE)
        expected = {"src/"+n: v for n, v in raw.items()}
        expected["pyproject.toml"] = candidate.project()
        expected["wheels/"+candidate.WHEEL] = (ARCHIVE/"wheels"/candidate.WHEEL).read_bytes()
        manifest = (ARCHIVE/"SHA256SUMS").read_text().splitlines()
        self.assertEqual(manifest, [f"{sha256(data).hexdigest()}  {name}"
                                    for name, data in sorted(expected.items())])
        for name, data in expected.items():
            self.assertEqual((ARCHIVE/name).read_bytes(), data)
        with candidate.configure():
            candidate.base.verify(ARCHIVE/"wheels"/candidate.WHEEL, raw, PIN)

    def test_reject_foreign_parent_or_incomplete_intake(self):
        with tempfile.TemporaryDirectory() as d:
            wrong = Path(d)/"other"
            wrong.write_bytes(b"def something_else(): pass\n")
            with self.assertRaisesRegex(ValueError, "delivery wheel"):
                candidate.sources(SOURCE, origin=wrong)
            with self.assertRaisesRegex(ValueError, "register"):
                candidate.sources(wrong)
            with self.assertRaises(FileExistsError):
                candidate.build(Path(d))


if __name__ == "__main__":
    unittest.main()
