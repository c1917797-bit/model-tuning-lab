"""CPU-only checks. No capture, NPU, model, remote connection or collective."""
from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

import strict22 as ex


def fake_arm(arm, fault=None):
    outputs = {}
    for j, (src, dst) in enumerate(ex.EDGES):
        ref = np.arange(96*4, dtype=np.int16).reshape(96, 4)
        own = ref.copy()
        if arm == "strict" and fault == "identity" and j == 0:
            own[3, 1] ^= 1
        samples = []
        for mode in ex.MODES:
            bits = own.copy()
            if mode == "quarter" and j == 1 and (fault == "both" or
                                                 (arm == "true" and fault == "true_only")):
                bits[8, 2] ^= 1
                bits[12, 3] ^= 1
            samples.append(ex.sample(bits, ref, own, mode))
        outputs[dst] = dict(input_sha=sha256(src.encode()).hexdigest(),
                            captured_sha=sha256(ref).hexdigest(), samples=samples)
    return outputs


def fixture(fault=None):
    cfg = dict(native_env={ex.KEY:"true"})
    cfg["pin"] = ex.identity(cfg)
    reports = {}
    for j, arm in enumerate(ex.ARMS):
        frame = dict(step=17, layer=3, n=96, edges=fake_arm(arm, fault))
        reports[arm] = [dict(rank=i, physical=i+2, pid=1+i+j*4, torch_version="test",
                             arm=arm, config=cfg, env={ex.KEY:arm}, frames=[deepcopy(frame)])
                        for i in range(4)]
    return cfg, reports


class TestPlacement(unittest.TestCase):
    def setUp(self):
        frames = patch.object(ex.runner, "FRAMES", [(17, 3, 96)])
        frames.start()
        self.addCleanup(frames.stop)

    def test_equal(self):
        result = ex.assess(*fixture())
        self.assertTrue(result["passed"])
        self.assertFalse(result["strict_activation_independently_proven"])
        self.assertEqual(result["denominator_rows_per_mode"], 192)
        self.assertEqual(result["comparisons_per_arm"], 8)
        self.assertNotIn("rows_b64", json.dumps(result))

    def test_strict_changed_identity_is_still_failure_even_if_stable(self):
        result = ex.assess(*fixture("identity"))
        self.assertFalse(result["passed"])
        self.assertTrue(result["gates"]["strict_vs_identity"])
        self.assertEqual(result["failure"], "strict_identity_vs_capture")
        self.assertEqual(result["first_failed_gate"]["first_row"], 3)
        self.assertEqual(result["first_failed_gate"]["first_col"], 1)

    def test_both_changed_placement(self):
        result = ex.assess(*fixture("both"))
        self.assertFalse(result["passed"])
        self.assertEqual(result["failure"], "strict_vs_identity")
        self.assertTrue(result["gates"]["strict_vs_true_same_placement"])
        self.assertEqual(result["first_failed_gate"]["rows"], 2)
        self.assertEqual(result["first_failed_gate"]["first_row"], 8)
        self.assertEqual(result["first_failed_gate"]["edge"], "ar2")

    def test_stable_strict_but_disagrees_with_true_for_same_placement(self):
        result = ex.assess(*fixture("true_only"))
        self.assertEqual(result["failure"], "strict_vs_true_same_placement")
        self.assertTrue(result["gates"]["strict_vs_capture"])
        self.assertEqual(result["first_failed_gate"]["first_row"], 8)

    def test_invalid_evidence(self):
        for fault in ("env", "duplicate_pid", "station", "counter", "input", "rowsha"):
            with self.subTest(fault=fault), self.assertRaises(RuntimeError):
                cfg, reports = fixture()
                record = reports["strict"][0]
                if fault == "env":
                    record["env"][ex.KEY] = "true"
                elif fault == "duplicate_pid":
                    record["pid"] = reports["true"][0]["pid"]
                elif fault == "station":
                    record["physical"] = 1
                elif fault == "input":
                    record["frames"][0]["edges"]["ar2"]["input_sha"] = "1"*64
                else:
                    for record in reports["strict"]:
                        sample = record["frames"][0]["edges"]["ar1"]["samples"][0]
                        if fault == "rowsha":
                            sample["rows_b64"] = ""
                        else:
                            sample["vs_capture"]["rows"] = 1
                ex.assess(cfg, reports)

    def test_order_and_isolated_inputs(self):
        import torch
        old_threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, old_threads)
        torch.set_num_threads(1)
        n = 96
        d = {k: torch.arange(n, dtype=torch.bfloat16).reshape(n, 1).expand(n, 5120).clone()
             for k in ("o", "ar1", "down", "ar2")}

        class Collective:
            calls = 0

            def all_reduce(self, data):
                # Signed zero at logical 0 differs by a BF16 bit only.
                # Physical position of logical 0 in quarter is n - n//4.
                if self.calls == 3:
                    data[n-n//4, 3] = -0.0
                self.calls += 1

        dist = Collective()
        edges = ex.probe(torch, dist, d, n)
        self.assertEqual(dist.calls, 8)
        self.assertEqual(edges["ar1"]["samples"][3]["vs_identity"],
                         dict(rows=1, first_row=0, first_col=3))
        self.assertTrue(all(x["vs_capture"]["rows"] == 0 for x in edges["ar2"]["samples"]))
        self.assertEqual(d["o"][0, 3].view(torch.int16).item(), 0)
        d["o"][0, 3] = float("nan")
        with self.assertRaises(RuntimeError):
            ex.probe(torch, dist, d, n)

    @patch.object(ex.runner.tw_inputs, "private")
    def test_owner_and_audit(self, _private):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            out = root/"results"
            out.mkdir()
            cfg, records = fixture("both")
            for arm in ex.ARMS:
                (out/arm).mkdir()
                (out/(arm+".rc")).write_text("0")
                (out/(arm+".log")).write_text("")
                for r in records[arm]:
                    (out/arm/f"rank-{r['rank']}.json").write_text(json.dumps(r))
            verdict = ex.audit(root, out, cfg["pin"])
            self.assertFalse(verdict["passed"])
            (out/"verdict.json").write_text(json.dumps(verdict))
            (root/"exit_code").write_text("2")
            inputs = []
            for i, r in enumerate(records["true"]):
                fields = {}
                for src, dst in ex.EDGES:
                    edge = r["frames"][0]["edges"][dst]
                    fields[src] = dict(sha256=edge["input_sha"])
                    fields[dst] = dict(sha256=edge["captured_sha"])
                folder = root/ex.runner.tw_inputs.PLUGIN/f"rank-{i}"
                folder.mkdir(parents=True)
                meta = folder/"17.json"
                meta.write_text(json.dumps(dict(tensors=fields)))
                inputs.append(ex.sha(meta))
            with patch.object(ex, "plan", return_value=(cfg, [dict(step=17, metadata=inputs)])):
                self.assertEqual(verdict, ex.audit(root, out))
                (root/"exit_code").write_text("0")
                with self.assertRaises(RuntimeError):
                    ex.audit(root, out)
            (out/"strict.log").write_text("HCCL_DETERMINISTIC strict not supported")
            self.assertEqual(ex.audit(root, out)["failure"], "strict_runtime_rejected_setting")
            (out/"strict.rc").write_text("1")
            self.assertEqual(ex.audit(root, out)["failure"], "strict_runtime_failed_or_unsupported")


if __name__ == "__main__":
    unittest.main()
