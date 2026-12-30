"""Verify original worker ZIP bytes, independent import, denial and unpacked drift."""

from contextlib import redirect_stdout
import hashlib
from io import BytesIO, StringIO
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
with patch.object(sys, "path", [str(SCRIPTS), *sys.path]):
    import switch_ascend_delivery as pkg


class Delivery(unittest.TestCase):
    def setUp(self):
        env = patch.object(sys, "path", [str(SCRIPTS), *sys.path])
        env.start()
        self.addCleanup(env.stop)
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.data = pkg.build()
        self.pin = hashlib.sha256(self.data).hexdigest()

    def test_isolated_worker_import_without_runtime_or_repository(self):
        self.assertEqual(self.data, pkg.build())
        report = pkg.verify(self.data, expected_sha256=self.pin, scripts=SCRIPTS)
        self.assertTrue(report["installed_checked"])
        self.assertFalse(report["enabled"] or report["deployment_permitted"])
        archive = self.root / "source.zip"
        archive.write_bytes(self.data)
        with ZipFile(archive) as z:
            self.assertEqual(
                sorted(z.namelist()),
                sorted(pkg.NAME + "/" + key for key in ["MANIFEST.json", *report["files"]]),
            )
            manifest = json.loads(z.read(pkg.NAME + "/MANIFEST.json"))
            self.assertEqual(set(manifest["targets"]), {"0.23.0", "0.30.0"})
            for name in pkg.MODULES:
                self.assertEqual(
                    z.read(pkg.NAME + "/scripts/" + name), (SCRIPTS / name).read_bytes()
                )
        program = """
import json,sys
sys.path.insert(0,sys.argv[1])
import switch_ascend_probe_worker as rank, switch_ascend_profile_worker as profile
import switch_ascend_trace_worker as trace
import switch_ascend_trace_merge as merge, switch_ascend_trace_reader as reader
import switch_ascend_trace_rpc as rpc, switch_ascend_trace_binding as binding
import switch_profile_chunks as chunks
assert not any(k in sys.modules for k in ('torch','torch_npu','vllm','acl','switch_trial'))
print(json.dumps([rank.code_pin(),profile.code_sha256(),trace.code_pin(),
                  merge.code_pin(),reader.code_pin(),rpc.code_pin(),binding.code_pin(),
                  chunks.code_pin()]))
"""
        result = subprocess.run(
            [sys.executable, "-I", "-S", "-B", "-c", program, str(archive / pkg.NAME / "scripts")],
            cwd=self.root,
            timeout=15,
            check=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        self.assertEqual(
            json.loads(result.stdout), [report["files"]["scripts/" + n] for n in pkg.MODULES]
        )
        self.assertEqual(list(self.root.iterdir()), [archive])

    def test_external_digest_and_exact_rebuild_required(self):
        with self.assertRaises(ValueError):
            pkg.verify(self.data, expected_sha256="b" * 64)
        buffer = BytesIO(self.data)
        with ZipFile(buffer, "a") as z:
            z.writestr(pkg.NAME + "/scripts/sitecustomize.py", b"")
        extra = buffer.getvalue()
        with self.assertRaises(ValueError):
            pkg.verify(extra, expected_sha256=hashlib.sha256(extra).hexdigest())

    def test_cli_wont_replace_archive_and_rejects_installed_drift(self):
        out = self.root / "delivery"
        stream = StringIO()
        with redirect_stdout(stream):
            pkg.main(["--out", str(out)])
        result = json.loads(stream.getvalue())
        archive = out / result["archive"]
        self.assertEqual(result["archive_sha256"], self.pin)
        self.assertEqual(archive.read_bytes(), self.data)
        with self.assertRaises(FileExistsError):
            pkg.main(["--out", str(out)])
        with ZipFile(archive) as z:
            for name in pkg.MODULES:
                (self.root / name).write_bytes(z.read(pkg.NAME + "/scripts/" + name))
        args = ["--verify", str(archive), "--sha256", self.pin, "--scripts", str(self.root)]
        with redirect_stdout(StringIO()):
            pkg.main(args)
        (self.root / pkg.MODULES[0]).write_bytes(b"pass")
        with self.assertRaisesRegex(ValueError, "worker drift"):
            pkg.main(args)
