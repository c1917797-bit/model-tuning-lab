"""Confirm that an optional deployment cannot change the measured replay core."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import alt_deploy as alt
import lean_depth
import lean_variant
import tail21_deploy as candidate


class TailDeployment(unittest.TestCase):
    def test_exact_core(self):
        with TemporaryDirectory() as tmp:
            depth, source, out = [Path(tmp)/k for k in ("depth", "source", "out")]
            lean_variant.materialize(depth, lean_depth.render(alt.HERE, alt.HERE/"tw_lean.py", 6, 6), True)
            alt.deploy(depth, source, True)
            result = candidate.deploy(source, out, True)
            self.assertEqual(candidate.deploy(source, out, False), result)
            changed = {k for k in result["files"] if (out/k).read_bytes() != (source/k).read_bytes()}
            self.assertEqual(changed, {"tw_lean.py"})
            self.assertEqual(result["files"]["tw_lean.py"], candidate.CANDIDATE)
            with self.assertRaises(FileExistsError):
                candidate.deploy(source, out, True)
            (out/"tw_lean.py").write_bytes((source/"tw_lean.py").read_bytes())
            with self.assertRaises(ValueError):
                candidate.deploy(source, out, False)
