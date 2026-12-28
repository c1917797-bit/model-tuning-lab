"""Independent release checks. No serving process, model or device needed."""
import json
from pathlib import Path
import tempfile
import unittest

import package341 as ship
import verify370 as v


class FrozenRelease(unittest.TestCase):
    def setUp(self):
        self.release = ship.ROOT / ship.BASE / "releases/q38_weave/0.2.0"
        self.data = json.loads((ship.ROOT/ship.BASE/"reports/Q38_WEAVE_020_NUMERICS.json").read_bytes())
        self.report = ship.audit()

    def test_release_identity(self):
        self.assertEqual(v.sources(self.release/"plugin"), 7)
        files = ship.extract((ship.ROOT/ship.PACKAGE).read_bytes())
        for name, blob in files.items():
            self.assertEqual((self.release/name).read_bytes(), blob, name)
        archive = json.loads((ship.ROOT/".agents/experiments"/(v.RECEIPT+".yaml")).read_bytes())
        for k, item in self.data["proofs"].items():
            self.assertEqual(archive["reads"][k]["proof"], item)
            self.assertEqual(archive["reads"][k]["digest"], v.PROOFS[k])
        result = v.observed(self.data, self.report)
        self.assertFalse(result["32"]["original_depth_pass"])
        self.assertEqual(result["32"]["paired_block_shifts"], 136)
        self.assertEqual(sum(r["active_cache_pairs"] for r in result.values()), 1203712)
        self.assertFalse(self.report["free_token_lossless"])

    def test_changed_source_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, data in ship.extract((ship.ROOT/ship.PACKAGE).read_bytes()).items():
                f = root/name
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_bytes(data)
            (root/"plugin/src/q38_weave/tw_live.py").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "module drift"):
                v.sources(root/"plugin")

    def test_changed_depth_verdict_fails(self):
        self.data["proofs"]["q32"]["original_exact"] = True
        with self.assertRaisesRegex(ValueError, "receipt q32"):
            v.observed(self.data, self.report)

    def test_missing_order_control_fails(self):
        self.report["profiles"]["64"]["same_schedule_exact"] = 95
        with self.assertRaisesRegex(ValueError, "controlled responses"):
            v.observed(self.data, self.report)


if __name__ == "__main__":
    unittest.main()
