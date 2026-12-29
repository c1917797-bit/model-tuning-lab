"""CPU contract tests only. Never invoke the NPU path from these tests."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import switch_projection as probe
finally:
    sys.path.pop(0)


class LeaseTests(unittest.TestCase):
    def test_device_mapping(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "physical-mapping.json"
            file.write_text('{"logical":0,"physical":4,"visible_count":1}', encoding="utf-8")
            env = {"QWEN_RUN_EVIDENCE": root, "ASCEND_RT_VISIBLE_DEVICES": "2"}
            self.assertEqual(probe._mapping(env)["physical"], 4)
            for value in ["4", "0,1", ""]:
                env["ASCEND_RT_VISIBLE_DEVICES"] = value
                with self.assertRaises(ValueError):
                    probe._mapping(env)

    def test_actual_process(self):
        table = "| 4     910B4     | OK |\n| 4   0 | 23849 | python3 | 256 |\n"
        self.assertEqual(probe._pid_proof(table, 4, {23849})["chip"], 0)
        for data, physical, pids in [
                (table, 2, {23849}), (table, 4, {2384}),
                (table.replace("910B4", "910B3"), 4, {23849})]:
            with self.assertRaises(ValueError):
                probe._pid_proof(data, physical, pids)

    def test_denies_invalid_plan(self):
        for rows, digest in [([3], "a"*64), ([1, 1], "a"*64), ([2], "abc")]:
            with self.assertRaises(ValueError):
                probe.run(None, rows, digest)
