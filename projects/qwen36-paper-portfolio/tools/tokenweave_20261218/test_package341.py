"""Verify the standalone installer without importing torch on the test host."""
from hashlib import sha256
from pathlib import Path
import tempfile
import tomllib
import unittest
from unittest.mock import patch

import package341 as ship


class ReleaseTests(unittest.TestCase):
    def test_exact_payload_and_entry(self):
        files = ship.extract((ship.ROOT/ship.PACKAGE).read_bytes())
        self.assertEqual(len([s for s in files if s.startswith("plugin/src/")]), 7)
        meta = tomllib.loads(files["plugin/pyproject.toml"].decode())["project"]
        self.assertEqual(meta["version"], "0.2.0")
        self.assertEqual(meta["entry-points"]["vllm.general_plugins"],
                         {"q38_weave": "q38_weave:register"})
        self.assertEqual(sha256(files["plugin/wheels/"+ship.FILENAME]).hexdigest(), ship.WHEEL)

    def test_other_version_or_mismatched_code(self):
        wheel = (ship.ROOT/ship.PACKAGE).read_bytes()
        with self.assertRaises(ValueError):
            ship.extract(wheel+b"\0")
        with patch.object(ship, "original", return_value=b"changed"), self.assertRaises(ValueError):
            ship.extract(wheel)

    def test_dirty_tree_rejected_before_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp)/"prior.zip"
            dst.write_bytes(b"earlier experiment")
            with patch.object(ship.sp, "check_output") as call:
                call.side_effect = ["0"*40, b"uncommitted"]
                with self.assertRaises(ValueError):
                    ship.build(dst)
            self.assertEqual(dst.read_bytes(), b"earlier experiment")


if __name__ == "__main__":
    unittest.main()
