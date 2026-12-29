"""Local synthetic regressions. A hardware profiler must never be imported here."""

from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
import switch_reprofile as rp  # noqa: E402


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


class ReprofileCases(unittest.TestCase):
    def setUp(self):
        work = tempfile.TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def sample(
        self, name, offset=0, comm=False, fail=None, identity="same", treatment=None, repeat=False
    ):
        calls = []

        def step(run, phase, index):
            calls.append(phase)
            rows = []
            for rank in (1, 0):
                start = offset + rank * 100000 + index * 10000
                rows.append(
                    dict(
                        run_id=run,
                        rank=rank,
                        phase=phase,
                        step=index,
                        device=0,
                        tokens=16 if phase == "decode" else 128,
                        start_ns=start,
                        end_ns=start + 10000,
                    )
                )
            if fail == "rank":
                rows.pop()
            if fail == "run":
                rows[0]["run_id"] = "wrong"
            if fail == "tokens" and phase == "decode" and index == 3:
                rows[0]["tokens"] = 1
            return rows

        @contextmanager
        def export(raw, run_id, expected_ranks):
            calls.append("start")
            yield
            calls.append("stop")
            if fail == "export":
                raise RuntimeError("sensitive path")
            for rank in range(expected_ranks):
                folder = raw / f"rank-{rank}"
                folder.mkdir()
                if fail == "missing" and rank:
                    continue
                rows = ["Device,Name,Type,Start(ns),End(ns),synthetic"]
                for i in range(1, 4):
                    start = offset + rank * 100000 + i * 10000
                    task = "AllReduce,HCCL" if comm and i > 1 else "MatMul,AI_CORE"
                    if fail == "disagreement" and rank:
                        task = "AllReduce,HCCL"
                    rows.append(f"0,{task},{start},{start + 8000},true")
                (folder / "kernel_details.csv").write_text("\n".join(rows))

        if repeat:
            return rp.reprofile(
                self.root / "base",
                self.root / name,
                run_id=name,
                identity_sha256=sha(identity),
                treatment_sha256=sha(treatment or name),
                capture=export,
                step=step,
            )
        result = rp.collect(
            self.root / name,
            run_id=name,
            identity_sha256=sha(identity),
            treatment_sha256=sha(treatment or name),
            expected_ranks=2,
            capture=export,
            step=step,
            warmup=1,
            prefill=1,
            decode=2,
        )
        self.assertEqual(result, json.loads((self.root / name / "receipt.json").read_bytes()))
        if result["status"] == "collected":
            self.assertEqual(calls, ["warmup", "start", "prefill", "decode", "decode", "stop"])
        return result

    def test_pair_shift_and_retry(self):
        before = self.sample("base")
        self.assertEqual(before["status"], "collected", before)
        self.sample("patch", offset=200000, comm=True)
        pair = rp.pair(self.root / "base", self.root / "patch")
        self.assertEqual(pair["status"], "compared", pair)
        self.assertTrue(pair["shifted"] and pair["next_round"])
        self.assertEqual(pair["after"], "communication")
        self.assertFalse(pair["phases"]["prefill"]["shifted"])
        self.assertTrue(pair["synthetic"])
        self.assertFalse(pair["deployment_permitted"])
        self.assertFalse(
            rp.pair(self.root / "base", self.root / "patch", goal_met=True)["next_round"]
        )
        self.sample("same", offset=500000)
        pair = rp.pair(self.root / "base", self.root / "same")
        self.assertFalse(pair["shifted"])
        self.assertEqual(pair["next_action"], "replan")

    def test_replay_drift_and_tamper(self):
        self.sample("base")
        self.sample("replay")
        self.sample("drift", offset=300000, identity="other")
        self.sample("same_treatment", offset=400000, treatment="base")
        self.sample("changed", offset=500000)
        path = self.root / "changed" / "raw" / "rank-0" / "kernel_details.csv"
        path.write_text(path.read_text().replace("MatMul", "Gemm"))
        for name in ("replay", "drift", "same_treatment", "changed", "base"):
            with self.subTest(name=name):
                self.assertEqual(rp.pair(self.root / "base", self.root / name)["status"], "failed")

    def test_auto_reprofile_and_export_failure(self):
        baseline = self.sample("base")
        result = self.sample("changed", offset=500000, repeat=True, comm=True)
        self.assertEqual(result["before_sha256"], baseline["receipt_sha256"])
        self.assertTrue(result["shifted"])
        self.assertEqual(result, json.loads((self.root / "changed" / "pair.json").read_bytes()))
        failed = self.sample("broken", repeat=True, fail="export")
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["next_action"], "inspect_failure")
        self.assertEqual(
            json.loads((self.root / "broken" / "receipt.json").read_bytes())["stage"], "export"
        )
        with self.assertRaises(ValueError):
            self.sample("drift", repeat=True, identity="other")
        self.assertFalse((self.root / "drift").exists())

    def test_bad_windows_and_export_failure(self):
        for fail in ("rank", "run", "tokens", "export", "missing"):
            result = self.sample(fail, fail=fail)
            self.assertEqual(result["status"], "failed")
            self.assertNotIn("sensitive", json.dumps(result))
        self.assertEqual(rp.pair(self.root / "rank", self.root / "export")["status"], "failed")
        with self.assertRaises(ValueError):
            rp.collect(
                self.root / "unsafe",
                run_id="run",
                identity_sha256=sha("id"),
                treatment_sha256=sha("a"),
                expected_ranks=1,
                step=None,
                capture=None,
                decode=1,
            )
        self.assertFalse((self.root / "unsafe").exists())

    def test_uncertain(self):
        self.sample("base")
        self.sample("patch", offset=300000, fail="disagreement")
        pair = rp.pair(self.root / "base", self.root / "patch", goal_met=True)
        self.assertEqual(pair["status"], "inconclusive")
        self.assertEqual(pair["next_action"], "recapture")
        self.assertIsNone(pair["shifted"])


if __name__ == "__main__":
    unittest.main()
