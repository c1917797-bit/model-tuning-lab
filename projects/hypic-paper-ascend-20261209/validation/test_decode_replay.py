"""Exercise replay proof checks with synthetic data only. No model or NPU imports."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import audit_decode_replay as audit
import audit_before_replay as before
import prepare_trace


class TestReplay(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root/"trace").mkdir()

    def fixture(self, defect=None):
        for rank in range(4):
            path = self.root/"trace"/f"graph-{rank}.jsonl"
            lines = []
            for step in range(1, 10):
                active = step >= 5
                if step == 5:
                    lines.append(dict(event="installed", step=5))
                    for layer in range(48):
                        name = "other" if rank == 3 and defect == "layer" and layer == 0 else (
                            f"language_model.model.layers.{layer + layer//3}.linear_attn")
                        lines.append(dict(event="capture", step=5, prefix=name, layers=layer, checked=layer,
                                          cache=[[905, 4, 2560], [905, 12, 128, 128]]))
                if rank == 3 and step == 8 and defect == "missing":
                    continue
                count = 48 if active else 0
                lines.append(dict(event="step", step=step, layers=count, checked=(
                    47 if defect == "partial" and rank == 3 and step == 9 else count)))
            if rank == 3 and defect == "mismatch":
                lines.append(dict(event="mismatch", step=9))
            if defect == "state" and rank == 1:
                lines[5]["cache"][1][-1] += 1
            if defect == "order" and rank == 1:
                lines[4], lines[5] = lines[5], lines[4]
            pid = 20 if defect == "pid" else rank+20
            path.write_text("".join(json.dumps(dict(r, rank=rank, pid=pid))+"\n" for r in lines))

    def test_strictly_account_all_layers(self):
        self.fixture()
        result = audit.receipts(self.root, 9, True)
        self.assertEqual(result["checked_steps"], list(range(5, 10)))
        self.assertEqual(result["ranks"]["3"]["exact_checks"], 5*48)
        for defect in ("partial", "missing", "layer", "mismatch", "state", "order", "pid"):
            with self.subTest(defect=defect):
                self.fixture(defect)
                with self.assertRaises((ValueError, AssertionError, RuntimeError)):
                    audit.receipts(self.root, 9, True)

    def test_first_activation_boundary(self):
        path = self.root/"trace"/"rank-0.jsonl"
        full = [dict(step=i, rows=[dict(key=k, done=i*2, length=2, drafts=1)
                                   for k in audit.gate.KEYS[2:]]) for i in range(1, 10)]
        path.write_text("".join(json.dumps(f)+"\n" for f in full))
        result = before.before(self.root, dict(candidate_http={"pure_bs32_ticks": 9}, comparison={
            "mismatches": [dict(key="request-00", position=10), dict(key="request-01", position=11)]}))
        self.assertEqual(result["pre_activation_count"], 1)
        self.assertEqual(result["unresolved_count"], 1)
        self.assertEqual(result["before_first_replay"][0]["key"], "request-00")

    def test_replay_plugin_identity(self):
        dest = self.root/"isolated"
        prepare_trace.create(dest)
        pkg = dest/"replay_site"
        self.assertEqual(hashlib.sha256((pkg/"gdn_layer_replay.py").read_bytes()).hexdigest(),
                         "a75dd748bdc4e8d07ad2dff0e00d02a60f0d33206174280b5bbb8ce325042134")
        meta = next(pkg.glob("*.dist-info/entry_points.txt")).read_text()
        self.assertIn("[vllm.general_plugins]", meta)
        self.assertIn("gdn_layer_replay = gdn_layer_replay:register", meta)


if __name__ == "__main__":
    unittest.main()
