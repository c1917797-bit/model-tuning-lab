"""Synthetic, local-only task exports. No device discovery or remote calls."""

import hashlib
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_rewrite_export as export


HEADER = "Device_id,Task Name,Task Type,Task Start(us),Task Time(us)\n"
ROW = "0,MatMul,AI_CORE,1,2\n"


def _dev(device=0, rank=0, idle=False):
    return dict(device=device, rank=rank, idle=idle)


class Exports(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def make(self, text=HEADER + ROW, path="task_time.csv", devices=None):
        file = self.root / path
        file.parent.mkdir(parents=True, exist_ok=True)
        raw = text.replace("\n", "\r\n").encode("utf-8-sig")
        file.write_bytes(raw)
        return dict(
            path=path,
            sha256=hashlib.sha256(raw).hexdigest(),
            devices=[_dev()] if devices is None else devices,
        )

    def test_existing_four_device_synthetic_export_matches_msprof20(self):
        root = ROOT / "examples/switch_profile/compute"
        file = root / "kernel_details.csv"
        record = dict(
            path=file.name,
            sha256=hashlib.sha256(file.read_bytes()).hexdigest(),
            devices=[_dev(i, i) for i in range(4)],
        )
        report = export.load(root, [record])
        original, _ = export.ms.read_tasks([file])
        self.assertEqual(report["timelines"], original)
        self.assertEqual(report["files_sha256"], export.digest([record]))
        self.assertTrue(report["synthetic"])
        self.assertEqual(report["idle_ranks"], [])
        for i in range(4):
            self.assertEqual(
                report["metadata"][i][1],
                dict(canonical_label="silu_mul", shape=[16, 64], dtype="float32"),
            )

    def test_integer_ns_raw_clocks_end_aliases_and_sanitized_tie_sort(self):
        head = "Device,Task Name,Task Type,Task Start Time(µs),Task Duration(ns),Task End(us),Input Shapes,Input Data Types\n"
        text = head + (
            "7,secret-host/private-path,AI_CORE,9007199254741.010,3,9007199254741.013,,\n"
            '7,SiluAndMul,AI_VECTOR_CORE,9007199254741.001,9,,"2,8;2,8",BF16;BF16\n'
            '7,RmsNormGated,AI_CORE,9007199254741.001,,9007199254741.005,"4,8;4,8;8",FLOAT;FLOAT;FLOAT\n'
            "2,HcclAllReduce,HCCL,1,123,1.123,,\n"
        )
        decl = self.make(text, devices=[_dev(2, 1), _dev(7, 0), _dev(5, 2, True)])
        data = export.load(self.root, [decl])
        first = 9007199254741001
        self.assertEqual(data["timelines"][0][0], (first, first + 4, "compute", "rms_norm_gated"))
        self.assertEqual(data["timelines"][1], [(1000, 1123, "comm", "allreduce")])
        self.assertEqual(data["timelines"][2], [])
        self.assertEqual(data["metadata"][2], [])
        self.assertEqual(data["idle_ranks"], [2])
        self.assertFalse(data["synthetic"])
        self.assertNotIn("secret", json.dumps(data))
        meta = data["metadata"][0]
        self.assertEqual(
            meta[0], dict(canonical_label="rms_norm_gated", shape=[4, 8], dtype="float32")
        )
        self.assertEqual(meta[1], dict(canonical_label="silu_mul", shape=[2, 8], dtype="bfloat16"))
        self.assertIsNone(meta[2]["shape"])

    def test_task_end_and_stop_without_duration(self):
        for label in ("Task End", "Task Stop Time", "End Time", "Stop"):
            text = (
                f"Device_id,OP Type,Task Type,Start(s),{label}(ms)\n0,Memcpy,SDMA,0.001,1.000012\n"
            )
            row = self.make(text, "op_summary_001.csv")
            report = export.load(self.root, [row])
            self.assertEqual(report["timelines"][0], [(1000000, 1000012, "dma", "memcpy")])
        text = "Device_id,Kernel Name,Kernel Type,Start Time(μs),Duration(μs)\n0,MatMul,AI_CORE,1.300,0.001\n"
        self.assertEqual(
            export.load(self.root, [self.make(text, "kernel_details.csv")])["timelines"][0][0][:2],
            (1300, 1301),
        )

    def test_rank_local_remapping_header_only_and_missing_or_wrong_devices(self):
        a = self.make(path="msprof-rank0/task_time0.csv")
        b = self.make(
            HEADER + ROW.replace("1,2", "3,2"), "msprof-rank1/task_time0.csv", [_dev(0, 1)]
        )
        c = self.make(HEADER, "msprof-rank2/task_time.csv", [_dev(0, 2, True)])
        report = export.load(self.root, [c, a, b])
        self.assertEqual(report["idle_ranks"], [2])
        self.assertEqual(report["timelines"][1], [(3000, 5000, "compute", "matmul")])
        for files in (
            [a, c],
            [a, a],
            [dict(a, devices=[_dev(1)])],
            [dict(a, devices=[_dev(0, 0, True)])],
            [a, b, dict(c, devices=[_dev(0, 2)])],
            [a, dict(b, devices=[_dev(0, 0)])],
            [dict(a, devices=[_dev(0), _dev(1, 1)]), b],
        ):
            with self.assertRaises(ValueError):
                export.load(self.root, files)

    def test_reject_ambiguous_mappings_cross_family_and_duplicate_active_export(self):
        a = self.make()
        for links in (
            [_dev(0, 0), _dev(0, 1)],
            [_dev(0), _dev(1, 0)],
            [_dev(False)],
            [_dev(0, True)],
            [_dev(0, 0, 1)],
            [_dev(0, 1)],
            [],
        ):
            with self.assertRaises(ValueError):
                export.load(self.root, [dict(a, devices=links)])
        b = self.make(path="other/task_time1.csv", devices=[_dev(0, 1)])
        with self.assertRaisesRegex(ValueError, "reused active"):
            export.load(self.root, [a, b])
        c = self.make(HEADER + ROW.replace("1,2", "1,4"), "kernel_details.csv", [_dev(0, 1)])
        with self.assertRaisesRegex(ValueError, "families"):
            export.load(self.root, [a, c])

    def test_shape_aliases_require_real_operands(self):
        head = "Device_id,OP Type,Task Type,Start(ns),End(ns),Input Shape,Input DType\n"
        text = head + (
            '0,SiluMul,AI_CORE,1,3,"8,16;1,16",FP16;FP16\n'
            '0,SiluMul,AI_CORE,3,4,"8,16;8,16",FP16;FP32\n'
            '0,RmsNormGated,AI_CORE,4,5,"2,8;2,8;7",FLOAT;FLOAT;FLOAT\n'
            '0,RmsNorm,AI_CORE,5,7,"2,8;2,8;8",FLOAT;FLOAT;FLOAT\n'
            '0,customSiluMul,AI_CORE,7,9,"2,8;2,8",FLOAT;FLOAT\n'
        )
        report = export.load(self.root, [self.make(text, "op_summary.csv")])
        self.assertTrue(
            all(x["shape"] is None and x["dtype"] is None for x in report["metadata"][0])
        )
        self.assertNotEqual(report["metadata"][0][-1]["canonical_label"], "silu_mul")

    def test_synthetic_flags_missing_clocks_and_csv_ambiguity(self):
        marked = HEADER.rstrip() + ",Synthetic\n"
        true = ROW.rstrip() + ",true\n"
        for text in (
            marked + true + ROW.rstrip() + ",false\n",
            marked + ROW.rstrip() + ",maybe\n",
            HEADER.replace("(us)", "") + ROW,
            HEADER + ROW.replace(",1,2", ",-,2"),
            HEADER + ROW.replace(",1,2", ",1,NaN"),
            HEADER + ROW.replace(",1,2", ",1,0.0001"),
            HEADER + ROW.replace(",1,2", ",1,0"),
            HEADER + ROW.replace(",1,2", ",1,-2"),
            HEADER.rstrip() + ",Task End(us)\n" + ROW.rstrip() + ",4\n",
            HEADER.rstrip() + ",Duration(ms)\n" + ROW.rstrip() + ",3\n",
            HEADER.rstrip() + ",Start Time(us)\n" + ROW.rstrip() + ",1\n",
            HEADER.rstrip() + ",Device ID\n" + ROW.rstrip() + ",0\n",
            HEADER + ROW.rstrip() + ",more\n",
            HEADER + '0,"open,AI_CORE,1,2\n',
        ):
            with self.subTest(text=text), self.assertRaises(ValueError):
                export.load(self.root, [self.make(text)])
        a = self.make(marked + true)
        b = self.make(path="task_time_1.csv", devices=[_dev(0, 1)])
        with self.assertRaisesRegex(ValueError, "synthetic"):
            export.load(self.root, [a, b])
        hint = self.make(HEADER.rstrip() + ",Scope\n" + ROW.rstrip() + ",cpu_diagnostic\n")
        self.assertTrue(export.load(self.root, [hint])["synthetic"])

    def test_no_traversal_aliases_links_or_unpinned_bytes(self):
        rec = self.make()
        for path in (
            "../task_time.csv",
            "/task_time.csv",
            "a/../task_time.csv",
            "./task_time.csv",
            "a//task_time.csv",
            "a\\task_time.csv",
            "C:task_time.csv",
            "NUL/task_time.csv",
            "a./task_time.csv",
            "task_time:file.csv",
            "file.csv",
        ):
            with self.subTest(path=path), self.assertRaises(ValueError):
                export.load(self.root, [dict(rec, path=path)])
        with self.assertRaisesRegex(ValueError, "SHA256"):
            export.load(self.root, [dict(rec, sha256=export.digest("not this CSV"))])
        # Exercise hard-link rejection even on hosts that forbid link creation.
        lstat = Path.lstat

        def linked(path):
            state = lstat(path)
            if path.name == rec["path"]:
                return SimpleNamespace(st_mode=state.st_mode, st_nlink=2)
            return state

        with (
            patch.object(Path, "lstat", linked),
            self.assertRaisesRegex(ValueError, "without links"),
        ):
            export.load(self.root, [rec])

    def test_mutation_after_read_is_not_published(self):
        rec = self.make()
        read = export._read

        def mutate(*args):
            read(*args)
            (self.root / rec["path"]).write_text(HEADER, encoding="utf-8")

        with patch.object(export, "_read", mutate), self.assertRaisesRegex(ValueError, "changed"):
            export.load(self.root, [rec])

    def test_explicit_run_identity_cannot_mix_independent_exports(self):
        head = HEADER.rstrip() + ",Run ID\n"
        row = ROW.rstrip() + ",private-capture-a\n"
        first = self.make(head + row)
        other = self.make(head + row.replace("1,2", "3,2"), "task_time_1.csv", [_dev(0, 1)])
        self.assertNotIn("private-capture", json.dumps(export.load(self.root, [first, other])))
        changed = self.make(
            head + row.replace("capture-a", "capture-b"), "task_time_1.csv", [_dev(0, 1)]
        )
        with self.assertRaisesRegex(ValueError, "capture identifiers"):
            export.load(self.root, [first, changed])


if __name__ == "__main__":
    unittest.main()
