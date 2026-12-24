import hashlib
import importlib.util
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("build_delivery", ROOT / "scripts/build_delivery.py")
delivery = importlib.util.module_from_spec(spec)
spec.loader.exec_module(delivery)


class SourceArchive(unittest.TestCase):
    def test_inventory(self):
        for name, sha in {
            "hypic-prefix/0.2.0.dev1": "ba51728833cf74682965b457fe87f229a4c4505ab7624e0cefb8545225c4b6ec",
            "hypic-v2p2/2.2.0": "31b4690502f0be69fd51aca52c13fca9d325acf2054c18c406a8edfc7bb7443a",
            "q38-weave/0.2.0": "338ecf318a878f96cc49f74b9ff5b499e5db7593ce935e8d8908cca83b59df5b",
        }.items():
            folder = delivery.ROOT / name
            self.assertEqual(delivery.digest((folder / "SOURCE.json").read_bytes()), sha)
            self.assertFalse(delivery.read(folder)["production_approved"])
        for f in delivery.ROOT.glob("*/*/SOURCE.json"):
            delivery.read(f.parent)

    def test_changes_fail(self):
        name = "hypic-prefix/0.2.0.dev1"
        with tempfile.TemporaryDirectory() as tmp:
            copy = Path(tmp) / name
            shutil.copytree(delivery.ROOT / name, copy)
            delivery.read(copy)
            (copy / "source/pyproject.toml").write_text("different")
            with self.assertRaises(ValueError):
                delivery.read(copy)

    def test_client_identity(self):
        root = ROOT / "examples/hypic-prefix-replay"
        for name, expected in {
            "prefix_waves.py": "0ce7418ff9013627d7db1cf8ffb231b07789294639ff7c6e72e2e2393879223c",
            "fixed_prefix_waves.py": "bb93c13d641960eb70f8abee1f29e2054915c2d9cb973b3b0293a036b8f0c2c8",
            "audit_fixed_prefix_waves.py": "1837907172fdca7ccbf5e03dc406868c2ab4bb52fdd7975e71b90f2d7cf58f7d",
            "audit_prefix_waves.py": "dd3a3b7b24e16bb82aa4f38100b4e04578995dc81fcd570cd5cdb7f63fccaf4b",
            "audit_hypic_auto_repeat.py": "3dc354143ca97d56e272c23534f9c795caeddb9684883bc3228617e788587155",
        }.items():
            self.assertEqual(hashlib.sha256((root / name).read_bytes()).hexdigest(), expected)
