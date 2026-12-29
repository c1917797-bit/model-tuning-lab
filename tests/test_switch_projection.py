"""CPU contract tests only. Never invoke the NPU path from these tests."""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
try:
    import switch_projection as probe
finally:
    sys.path.pop(0)
try:
    import torch
except ImportError:
    torch = None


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


@unittest.skipIf(torch is None, "optional CPU torch")
class ProjectionTests(unittest.TestCase):
    def test_read_only_two_named_tensors(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            cfg = dict(hidden_size=5120, layer_types=["linear_attention"]*3+["full_attention"],
                       num_key_value_heads=1, head_dim=1)
            (root / "config.json").write_text(json.dumps({"text_config": cfg}))
            shard = root / "test.safetensors"
            keys = [probe.PREFIX + kind + ".weight" for kind in ("k_proj", "v_proj")]
            index = {"weight_map": dict.fromkeys(keys, shard.name)}
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
            buf = b"\x00\x00"*27
            blocks = {}
            for key, code in zip(keys, [b"\x80\x3f", b"\x00\x40"]):
                chunk = code*5120
                blocks[key] = dict(dtype="BF16", shape=[1, 5120],
                                   data_offsets=[len(buf), len(buf)+len(chunk)])
                buf += chunk
            header = json.dumps(blocks).encode()
            shard.write_bytes(len(header).to_bytes(8, "little")+header+buf)
            weights, ids = probe._weights(torch, root)
            self.assertEqual(weights[:, 0].tolist(), [1., 2.])
            self.assertEqual(ids["weight_sha256"]["k_proj"],
                             hashlib.sha256(b"\x80\x3f"*5120).hexdigest())
            shard.write_bytes(shard.read_bytes()[:-2])
            with self.assertRaisesRegex(ValueError, "offsets"):
                probe._weights(torch, root)

    def test_alternation_and_false_match_rejection(self):
        w = torch.eye(4, dtype=torch.bfloat16)
        project = probe._project

        def faulty(t, x, weight, rows):
            output = project(t, x, weight, rows)
            if rows == 8:
                output[0, 0] += 1
            return output

        sync = mock.Mock()
        with mock.patch.object(probe, "_project", faulty):
            results, orders = probe._measure(torch, w, [64, 32, 8], sync)
        self.assertEqual(sync.call_count, (probe.REPEATS+probe.WARMUP)*3*2)
        self.assertEqual(len(orders), probe.REPEATS)
        self.assertEqual(orders[0], orders[1][::-1])
        self.assertEqual(len(results["32"]["timing_ms"]), probe.REPEATS)
        self.assertTrue(results["32"]["correctness"])
        self.assertFalse(results["8"]["correctness"])
        self.assertGreater(results["8"]["max_abs"], 0)
        self.assertEqual(results["8"]["decision"], "rejected")

    def test_bit_identity(self):
        value = torch.tensor([0.0], dtype=torch.bfloat16)
        self.assertEqual(probe._compare(torch, value, -value), (False, 0.0))
        with self.assertRaises(ValueError):
            probe._compare(torch, value, torch.full_like(value, float("inf")))
