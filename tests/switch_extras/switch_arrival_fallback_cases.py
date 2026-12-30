"""Verify the actual CPU patch path once. Invalid evidence never starts a worker."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


class ArrivalFallback(unittest.TestCase):
    def setUp(self):
        scripts = str(Path(__file__).resolve().parents[2] / "scripts")
        path = patch.object(sys, "path", [scripts, *sys.path])
        path.start()
        self.addCleanup(path.stop)
        import switch_arrival_fallback as fallback
        import switch_patch as delivery

        self.fallback = fallback
        self.delivery = delivery
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def package(self):
        # Reproduce the exact output without also running build's three process checks.
        files = self.delivery._render(None)
        self.delivery._write(self.root / self.delivery.NAME, files)
        archive = self.delivery._zip(files)
        (self.root / (self.delivery.NAME + ".zip")).write_bytes(archive)
        return self.delivery._sha(archive)

    def test_partial_shape_hits_before_and_after_real_native_fallbacks(self):
        identity = self.package()
        observed = [[8, 64], [1, 64], [5, 64]]
        result = self.fallback.check(self.root, observed)
        self.assertEqual(result["archive_sha256"], identity)
        self.assertEqual(result["selected_shape"], [16, 64])
        self.assertEqual(result["fallback_shapes"], sorted(observed))
        self.assertEqual((result["hits"], result["fallbacks"]), (2, 3))
        self.assertTrue(result["activated"] and result["selected_close"] and result["rollback"])
        self.assertTrue(result["fallback_native_equal"] and result["post_rollback_native_equal"])
        self.assertFalse(result["performance_evidence"] or result["deployment_permitted"])
        self.assertFalse(result["device_requested"])
        self.assertNotIn("pid", json.dumps(result, allow_nan=False))
        self.assertNotIn(str(self.root), str(result))

    def test_reject_unsupported_shapes_and_duplicates_before_render(self):
        self.assertEqual(self.fallback._sizes([[4096, 64]]), [4096])
        bad = [
            [],
            [(1, 64)],
            [[True, 64]],
            [[1, 64.0]],
            [[1, 1, 64]],
            [[8, 32]],
            [[0, 64]],
            [[4097, 64]],
            [[16, 64]],
            [[8, 64], [8, 64]],
            [[n, 64] for n in range(17, 49)],
        ]
        with patch.object(self.delivery, "_render", side_effect=AssertionError):
            for shapes in bad:
                with self.subTest(shapes=shapes), self.assertRaisesRegex(ValueError, "shape"):
                    self.fallback.check(self.root, shapes)

    def test_reject_replaced_zip_or_patch_without_running_the_input(self):
        self.package()
        archive = self.root / (self.delivery.NAME + ".zip")
        entry = self.root / self.delivery.NAME / "patch.py"
        with patch.object(self.fallback.subprocess, "run", side_effect=AssertionError):
            for path in (archive, entry):
                original = path.read_bytes()
                path.write_bytes(original + b"\n")
                with self.subTest(name=path.name), self.assertRaisesRegex(ValueError, "differs"):
                    self.fallback.check(self.root, [[8, 64]])
                path.write_bytes(original)
