"""CPU-only controls for the read-only AddExample msprof summary CLI."""

import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


AGENTS = Path(__file__).resolve().parents[2]
CLI = AGENTS / "skills/ascend-operator-optimization/scripts/summarize_add_msprof.py"
SIZES = (1024, 4096, 16384, 65536, 1048576)


def task(size, index):
    shape = f"{size},1,1,1"
    return {
        "Device_id": "0", "OP Type": "AddExample", "Task Type": "AI_CORE",
        "Task Start Time(us)": f"1797528426450934.{index:03d}\t",
        "Task Duration(us)": 1000 if index % 23 < 3 else index % 23,
        "Input Shapes": f'"{shape};{shape}"', "Output Shapes": f'"{shape}"',
        "Input Data Types": "FLOAT;FLOAT", "Output Data Types": "FLOAT",
        "Block Num": 4 if size < 1048576 else 8,
        "aicore_time(us)": 2, "vec_time(us)": .25, "scalar_time(us)": 1.5,
        "mte2_time(us)": 1, "mte3_time(us)": .5, "total_cycles": 1234,
        "vec_ratio": .125, "scalar_ratio": .75, "mte2_ratio": .5, "mte3_ratio": .25,
        "icache_miss_rate": .001, "OP State": "dynamic",
    }


class ProfileSummary(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.csv = Path(tmp.name) / "op_summary.csv"
        self.rows = [task(n, 23 * i + j) for i, n in enumerate(SIZES) for j in range(23)]

    def invoke(self, *args, valid=False):
        with self.csv.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.rows[0])
            writer.writeheader()
            writer.writerows(self.rows)
        original = self.csv.read_bytes()
        result = subprocess.run([sys.executable, "-B", str(CLI), "--csv", str(self.csv), *args],
                                text=True, capture_output=True)
        self.assertEqual(self.csv.read_bytes(), original)
        self.assertEqual(result.returncode, 0 if valid else 2, result.stderr)
        if valid:
            return json.loads(result.stdout)
        self.assertFalse(result.stdout)
        self.assertIn("cannot summarize capture", result.stderr)

    def test_default_capture_excludes_warmup_and_hashes_original_bytes(self):
        result = self.invoke(valid=True)
        digest = hashlib.sha256(self.csv.read_bytes()).hexdigest()
        self.assertEqual(result["csv_sha256"], digest)
        self.assertEqual(result["marker"], "PMU-" + digest[:12])
        self.assertNotIn("cpu_checks", result)
        self.assertEqual([row["N"] for row in result["cases"]], list(SIZES))
        self.assertEqual([row["blocks"] for row in result["cases"]], [4, 4, 4, 4, 8])
        self.assertEqual(result["cases"][0], dict(
            N=1024, blocks=4, samples=20, warmup_omitted=3, task_us=12.5, core_us=2,
            vec_us=.25, scalar_us=1.5, mte2_us=1, mte3_us=.5, cycles=1234,
            vec_ratio=.125, scalar_ratio=.75, mte2_ratio=.5, mte3_ratio=.25,
            icache_miss_rate=.001))

    def test_explicit_capture_contract_and_outlier(self):
        self.rows = [task(128, i) for i in range(3)]
        for row, duration in zip(self.rows, (17, 2000, 15)):
            row["Device_id"] = "2"
            row["Task Duration(us)"] = duration
            row["Output Shapes"] = "128,1,1,1"
        result = self.invoke("--device", "2", "--warmup", "0", "--repeats", "3",
                             "--sizes", "128", valid=True)
        self.assertEqual(result["device"], 2)
        self.assertEqual(result["cases"][0]["task_us"], 17)

    def test_bad_rows_including_warmup_and_timestamp_precision(self):
        for field, value in (
            ("Device_id", "1"), ("OP Type", "Other"), ("Task Type", "AI_CPU"),
            ("Input Shapes", "1024,1,1,1;1023,1,1,1"), ("Output Shapes", "2048,1,1,1"),
            ("Input Data Types", "FLOAT;INT32"), ("Output Data Types", "FLOAT16"),
            ("Block Num", 0), ("Block Num", 2), ("Block Num", "1.5"),
            ("Task Start Time(us)", "1797528426450934.0009"), ("Task Start Time(us)", "NaN"),
            ("Task Duration(us)", "inf"), ("total_cycles", 0), ("vec_time(us)", -1),
            ("mte2_ratio", 1.1), ("scalar_ratio", "NaN"), ("mte3_time(us)", ""),
        ):
            with self.subTest(field=field, value=value):
                original = self.rows[2][field]
                self.rows[2][field] = value
                self.invoke()
                self.rows[2][field] = original

    def test_missing_extra_and_misgrouped_tasks(self):
        original = self.rows
        for rows in (original[:-1], original + [task(2048, 115)],
                     original[:22] + [task(4096, 22)] + original[23:]):
            with self.subTest(count=len(rows)):
                self.rows = rows
                self.invoke()

    def test_invalid_contract_and_missing_column(self):
        for args in (("--repeats", "0"), ("--device", "-1"), ("--warmup", "-1"),
                     ("--sizes", "1024", "1024"), ("--sizes", "0")):
            with self.subTest(args=args):
                self.invoke(*args)
        for row in self.rows:
            del row["scalar_time(us)"]
        self.invoke()


if __name__ == "__main__":
    unittest.main()
