"""Synthetic, local-only msprof regression controls."""

import json
from pathlib import Path
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
EXAMPLES = ROOT / "examples" / "switch_profile"
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from switch_profile import analyze
finally:
    sys.path.pop(0)


class ProfileTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.tasks = self.root / "task_time.csv"
        self.steps = self.root / "steps.csv"

    def load(self, rows, steps=None):
        self.tasks.write_text(
            "Device_id,Task Name,Task Type,Task Start(us),Task Time(us)\n" + rows,
            encoding="utf-8-sig",
        )
        if steps is not None:
            self.steps.write_text("step,start_us,end_us,phase\n" + steps)
        return analyze(self.root, expected_ranks=1)

    def test_compute_and_communication(self):
        a = analyze(EXAMPLES / "compute", expected_ranks=4)
        self.assertTrue(a["synthetic"])
        self.assertEqual(a["dominant"], "compute")
        self.assertAlmostEqual(a["features"]["compute"], 0.625)
        self.assertAlmostEqual(a["overlap_fraction"] + sum(a["features"].values()), 1)
        hot = a["hotspots"][0]
        self.assertEqual(
            (hot["label"], hot["shape"], hot["dtype"], hot["ranks"]),
            ("silu_mul", [16, 64], "float32", 4),
        )
        self.assertAlmostEqual(hot["exclusive_fraction"], 0.525)
        self.assertAlmostEqual(hot["serial_speedup_ceiling"], 1 / 0.475)
        self.assertAlmostEqual(a["phases"]["prefill"]["features"]["compute"], 0.65)
        self.assertAlmostEqual(a["phases"]["decode"]["features"]["compute"], 0.60)
        b = analyze(EXAMPLES / "communication", expected_ranks=4)
        self.assertEqual(b["dominant"], "communication")
        self.assertNotEqual(a["evidence_sha256"], b["evidence_sha256"])
        for rank in b["ranks"]:
            self.assertEqual(rank["comm_task_sum_us"], 214)
            self.assertEqual(rank["comm_union_us"], 154)
            self.assertEqual(rank["comm_compute_overlap_us"], 20)
            self.assertEqual(rank["communication_us"], 134)

    def test_unobserved_and_mixed(self):
        report = self.load("0,hide_this_graph/secret,AI_CORE,1,1\n", "0,0,10,decode\n")
        self.assertEqual(report["dominant"], "gap")
        self.assertEqual(report["features"]["gap"], 0.9)
        self.assertNotIn("secret", json.dumps(report))
        self.assertIn("gaps_are_unobserved_not_host_time", report["risks"])
        report = self.load("0,MatMulAllReduce,AI_CORE,0,10\n")
        self.assertEqual(report["dominant"], "unknown")
        self.assertEqual(report["unknown_fraction"], 1)

    def test_dma_and_missing_tasks(self):
        result = self.load("0,Memcpy,SDMA,0,90\n0,MatMul,AI_CORE,90,10\n")
        self.assertEqual(result["dominant"], "memory")
        self.assertIn("observed_span_without_step_boundaries", result["warnings"])
        result = self.load("0,Memcpy,SDMA,0,90\n0,MatMul,AI_CORE,-,10\n")
        self.assertEqual(result["dominant"], "unknown")
        self.assertIn("incomplete_task_timing", result["warnings"])
        result = analyze(EXAMPLES / "compute", expected_ranks=8)
        self.assertEqual(result["dominant"], "unknown")
        self.assertEqual(result["phases"]["decode"]["dominant"], "unknown")

    def test_overlap_with_unknown_and_repeated_compute(self):
        result = self.load("0,A,AI_CORE,0,100\n0,B,AI_CORE,10,80\n0,C,AICPU,10,50\n")
        self.assertEqual(result["overlap_fraction"], 0.5)
        self.assertEqual(result["features"]["compute"], 0.5)
        self.assertEqual(result["hotspots"][0]["exclusive_fraction"], 0.2)
        self.assertEqual(result["dominant"], "unknown")

    def test_phase_clipping(self):
        result = self.load(
            "0,AllReduce,HCCL,0,120\n0,MatMul,AI_CORE,120,80\n",
            "0,0,100,warmup\n1,100,200,prefill\n",
        )
        self.assertEqual(result["included_phases"], ["prefill"])
        self.assertEqual(result["phases"]["warmup"]["dominant"], "communication")
        self.assertEqual(result["dominant"], "compute")
        self.assertEqual(result["features"]["communication"], 0.2)
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.load("0,MatMul,AI_CORE,0,50\n", "0,0,50,prefill\n1,40,60,decode\n")
        with self.assertRaisesRegex(ValueError, "no timed tasks"):
            self.load("0,MatMul,AI_CORE,0,50\n", "0,100,200,decode\n")

    def test_rank_remapping_and_disagreement(self):
        for rank, event in enumerate(["0,MatMul,AI_CORE", "0,HCCL,HCCL"]):
            folder = self.root / f"msprof-rank{rank}"
            folder.mkdir()
            (folder / "kernel_details.csv").write_text(
                "Device,Name,Type,Start(ns),End(ns)\n" + event + ",0,5000\n"
            )
            bounds = [dict(rank=rank, device=rank, start_ns=0, end_ns=5000, step=0, tokens=16)]
            (folder / "windows.json").write_text(json.dumps(bounds))
        result = analyze(self.root, expected_ranks=2)
        self.assertIn("export_device_remapped", result["warnings"])
        self.assertEqual(result["dominant"], "unknown")
        self.assertEqual(result["ranks"][0]["span_us"], 5)
        (folder / "windows.json").unlink()
        with self.assertRaisesRegex(ValueError, "inconsistent steps"):
            analyze(self.root, expected_ranks=2)

    def test_op_type_only_and_ambiguous_signature(self):
        path = self.root / "op_summary_1.csv"
        content = (
            "Device_id,OP Type,Task Type,Task Start Time(us),Task Duration(us),"
            "Input Shapes,Input Data Types\n"
            '0,SiluAndMul,AI_CORE,10,8,"16,64;16,64",DT_FLOAT;DT_FLOAT\n'
        )
        path.write_text(content)
        a = analyze(self.root, expected_ranks=1)
        self.assertFalse(a["synthetic"])
        self.assertEqual(a["hotspots"][0]["shape"], [16, 64])
        path.write_text(content + '0,SiluAndMul,AI_CORE,18,8,"16,128",FLOAT\n')
        b = analyze(self.root, expected_ranks=1)
        self.assertIsNone(b["hotspots"][0]["shape"])
        self.assertNotEqual(a["evidence_sha256"], b["evidence_sha256"])

    def test_duplicate_capture_or_malformed_task(self):
        self.load("0,MatMul,AI_CORE,0,1\n")
        (self.root / "task_time2.csv").write_bytes(self.tasks.read_bytes())
        with self.assertRaisesRegex(ValueError, "duplicate device"):
            analyze(self.root, expected_ranks=1)
        with self.assertRaisesRegex(ValueError, "invalid msprof export"):
            self.load("1,MatMul\n")
