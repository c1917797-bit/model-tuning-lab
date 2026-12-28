"""S297 offline packaging checks using the pinned baseline and standard library."""
import base64
import csv
from hashlib import sha256
import io
import os
from pathlib import Path
import sys
import tempfile
from types import ModuleType
import unittest
from unittest.mock import patch
import zipfile

import build297 as b


OLD = b.PROJECT/"wheels/q38_weave-0.2.1-py3-none-any.whl"
PIN = "fa3580638bbbad3f7f1d4d071dede8bba107485fcb0fabcd60d7852bed1eda93"
NEW = "q38_weave-0.2.2rc1"
DIST = NEW+".dist-info/"
ENTRY = "q38_weave/__init__.py"
INTAKE = "q38_weave/intake.py"
COMPUTE = {"q38_weave/"+name+".py" for name in
           ("pack38", "tw_capture", "tw_lean", "tw_live", "tw_stream", "vtc22")}


def record(files):
    """Make a self-consistent RECORD even for a deliberately changed package."""
    out = io.StringIO()
    writer = csv.writer(out)
    for path, data in files.items():
        key = base64.urlsafe_b64encode(sha256(data).digest()).rstrip(b"=").decode()
        writer.writerow((path, "sha256="+key, len(data)))
    writer.writerow((DIST+"RECORD", "", ""))
    return out.getvalue().encode()


class Candidate(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.wheel = self.root/(NEW+"-py3-none-any.whl")
        self.source = b.HERE/"intake297.py"
        self.raw = b.sources(b.PROJECT, self.source)
        self.files = dict(self.raw)
        with zipfile.ZipFile(OLD) as z:
            for name in ("METADATA", "entry_points.txt", "WHEEL", "top_level.txt"):
                self.files[DIST+name] = z.read("q38_weave-0.2.1.dist-info/"+name).replace(
                    b"Version: 0.2.1", b"Version: 0.2.2rc1")

    def write(self, files, manifest=None):
        with zipfile.ZipFile(self.wheel, "w") as z:
            for name, data in files.items():
                z.writestr(name, data)
            z.writestr(DIST+"RECORD", record(files) if manifest is None else manifest)
        return sha256(self.wheel.read_bytes()).hexdigest()

    def test_only_entry_and_intake_differ(self):
        self.assertEqual(sha256(OLD.read_bytes()).hexdigest(), PIN)
        with zipfile.ZipFile(OLD) as z:
            self.assertEqual({n for n in z.namelist() if n.endswith(".py")}, COMPUTE | {ENTRY})
            self.assertEqual(set(self.raw), COMPUTE | {ENTRY, INTAKE})
            for name in COMPUTE:
                self.assertEqual(self.raw[name], z.read(name))
                self.assertEqual((b.PROJECT/"src"/name).read_bytes(), z.read(name))
            hook = b"    from . import intake\n    intake.register()\n"
            self.assertEqual(self.raw[ENTRY].count(hook), 1)
            self.assertEqual(self.raw[ENTRY].replace(hook, b"").replace(
                b"q38_weave 0.2.2rc1 ", b"q38_weave 0.2.1 "), z.read(ENTRY))
            self.assertEqual((b.PROJECT/"src"/ENTRY).read_bytes(), z.read(ENTRY))
        self.assertEqual(self.raw[INTAKE], self.source.read_bytes())
        with self.assertRaisesRegex(ValueError, "entry drift"):
            b.entry(self.raw[ENTRY])

    def test_pinned_input_rejects_source_or_wheel_drift(self):
        old = self.root/"wheels"/OLD.name
        old.parent.mkdir()
        old.write_bytes(OLD.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "base release"):
            b.sources(self.root, self.source)
        old.write_bytes(OLD.read_bytes())
        with zipfile.ZipFile(old) as z:
            z.extractall(self.root/"src", members=sorted(COMPUTE | {ENTRY}))
        module = self.root/"src/q38_weave/tw_live.py"
        module.write_bytes(module.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError, "base source"):
            b.sources(self.root, self.source)

    def test_only_explicit_allowlist_loads_intake_and_worker(self):
        self.write(self.files)
        class Worker:
            def init_device(self):
                raise AssertionError("registration must not initialize a device")
        native = Worker.init_device
        modules = {n: ModuleType(n) for n in
                   ("vllm_ascend", "vllm_ascend.worker", "vllm_ascend.worker.worker")}
        modules["vllm_ascend.worker.worker"].NPUWorker = Worker
        with patch.dict(sys.modules, modules), patch.object(sys, "path", [str(self.wheel), *sys.path]), \
                patch.dict(os.environ, {}, clear=True):
            for name in list(sys.modules):
                if name == "q38_weave" or name.startswith("q38_weave."):
                    del sys.modules[name]
            import q38_weave as plugin
            self.assertIn(self.wheel.name, plugin.__file__)
            for names in (None, "", "ascend", "ascend,q38_weave_extra"):
                if names is not None:
                    os.environ["VLLM_PLUGINS"] = names
                plugin.register()
                self.assertNotIn("q38_weave.intake", sys.modules)
                self.assertIs(Worker.init_device, native)
            os.environ["VLLM_PLUGINS"] = "ascend, q38_weave "
            from q38_weave import intake
            with patch.object(intake, "register") as engine:
                plugin.register()
                engine.assert_called_once_with()
                wrapped = Worker.init_device
                self.assertIs(wrapped.__wrapped__, native)
                plugin.register()
                self.assertIs(Worker.init_device, wrapped)

    def test_candidate_site_inventory_and_metadata(self):
        hashes = b.verify(self.wheel, self.raw, self.write(self.files))
        names = COMPUTE | {ENTRY, INTAKE, DIST+"METADATA", DIST+"entry_points.txt"}
        self.assertEqual(hashes, {k: sha256(self.files[k]).hexdigest() for k in names})
        site = self.root/"site"
        with zipfile.ZipFile(self.wheel) as z:
            z.extractall(site)
        b.site_check(site, hashes)
        with self.assertRaisesRegex(ValueError, "site"):
            b.site_check(site, {k:v for k,v in hashes.items() if k != INTAKE})
        data = (site/INTAKE).read_bytes()
        (site/INTAKE).write_bytes(data+b" ")
        with self.assertRaisesRegex(ValueError, "installation"):
            b.site_check(site, hashes)
        (site/INTAKE).write_bytes(data)
        (site/"q38_weave/unexpected.py").write_bytes(b"")
        with self.assertRaisesRegex(ValueError, "extra file"):
            b.site_check(site, hashes)

    def test_installed_metadata_even_with_updated_digests(self):
        hashes = b.verify(self.wheel, self.raw, self.write(self.files))
        site = self.root/"site"
        with zipfile.ZipFile(self.wheel) as z:
            z.extractall(site)
        for field, old, new in (("METADATA", b"Name: q38-weave", b"Name: unrelated"),
                                ("METADATA", b"0.2.2rc1", b"0.2.1"),
                                ("entry_points.txt", b"q38_weave:register", b"q38_weave:other")):
            key = DIST+field
            data = self.files[key].replace(old, new)
            self.assertNotEqual(data, self.files[key])
            (site/key).write_bytes(data)
            altered = dict(hashes, **{key: sha256(data).hexdigest()})
            with self.subTest(field=field, new=new), self.assertRaisesRegex(ValueError, "installed metadata"):
                b.site_check(site, altered)
            (site/key).write_bytes(self.files[key])

    def test_self_consistent_bad_wheels(self):
        meta = DIST+"METADATA"
        for field, value, reason in [
                (INTAKE, None, "wheel contents"),
                ("q38_weave/debug.py", b"", "wheel contents"),
                (DIST+"top_level.txt", b"other\n", "wheel contents"),
                ("q38_weave/tw_live.py", b"changed", "payload drift"),
                (DIST+"entry_points.txt", b"[vllm.general_plugins]\nother = q38_weave:register\n", "entry point"),
                (meta, self.files[meta].replace(b"0.2.2rc1", b"0.2.1"), "package identity"),
                (meta, self.files[meta].replace(b"Name: q38-weave", b"Name: other"), "package identity"),
                (meta, b"Requires-Dist: other\n"+self.files[meta], "package identity")]:
            files = dict(self.files)
            if value is None:
                del files[field]
            else:
                files[field] = value
            pin = self.write(files)
            with self.subTest(field=field, reason=reason), self.assertRaisesRegex(ValueError, reason):
                b.verify(self.wheel, self.raw, pin)

    def test_wheel_and_record_integrity(self):
        self.write(self.files)
        with self.assertRaisesRegex(ValueError, "wheel"):
            b.verify(self.wheel, self.raw, PIN)
        manifest = record(self.files)
        for bad in (manifest.split(b"\n", 1)[1], manifest.replace(b"sha256=", b"sha512=", 1),
                    manifest.replace(b"RECORD,,", b"RECORD,,1"),
                    manifest.replace(b"," + str(len(self.files[ENTRY])).encode() + b"\r\n", b",0\r\n", 1)):
            self.assertNotEqual(bad, manifest)
            with self.assertRaisesRegex(ValueError, "RECORD"):
                b.verify(self.wheel, self.raw, self.write(self.files, bad))


if __name__ == "__main__":
    unittest.main()
