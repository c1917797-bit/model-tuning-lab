"""CPU-only counterexamples for the stable30 four-workload confirmation."""
from copy import deepcopy
import hashlib
import importlib.util
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / ".agents/skills/ascend-operator-optimization/scripts/audit_tp_matrix.py"
SPEC = importlib.util.spec_from_file_location("tp_matrix", SCRIPT)
matrix = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(matrix)


def fixture():
    cases = (("b4s", 4096, 1, 6), ("b4b", 4096, 32, 4),
             ("b8s", 8192, 1, 6), ("b8b", 8192, 32, 4))
    runs, historical = [], {}
    for tag, prompt, batch, count in cases:
        reference = dict(source="native_eager", batch=batch, output_digest="native-" + tag)
        historical[tag] = dict(verified=True, run="u"+tag[1:], guard="guard", reference=deepcopy(reference))
        pairs = [dict(iteration=i, baseline_ns=1_300_000_000, trial_ns=1_000_000_000,
                      at_least_30pct=True) for i in range(count)]
        runs.append(dict(run=tag, verified=True, policy_sha256=matrix.POLICY, guard="guard",
                         prompt_tokens=prompt, batch=batch, output_tokens=16, reference=reference,
                         ranks=dict(workers=[10, 11, 12, 13]), token_mismatches=0,
                         compared_tokens=(6 + 4*count)*batch*16,
                         comparisons=dict(combined=dict(arm=3, pairs=count, pair_rows=pairs))))
    return (dict(verified=True, threshold_pct=30, complete_matrix=True, common_guard=True,
                 common_policy=True, all_workloads_at_target=True, pooled_at_least_30pct=True,
                 runs=runs), historical)


class MatrixTest(unittest.TestCase):
    def setUp(self):
        self.report, self.history = fixture()

    def test_exact_threshold(self):
        result = matrix.validate_matrix(self.report, self.history)
        self.assertEqual((result["pairs"], result["compared_tokens"]), (20, 23488))
        self.assertEqual((result["floor_pct"], result["pooled_gain_pct"]), (30, 30))

    def test_missing_workload_or_iteration(self):
        reduced = deepcopy(self.report)
        reduced["runs"].pop()
        with self.assertRaisesRegex(ValueError, "workload"):
            matrix.validate_matrix(reduced, self.history)
        for i in range(4):
            report = deepcopy(self.report)
            combined = report["runs"][i]["comparisons"]["combined"]
            combined["pair_rows"].pop()
            combined["pairs"] -= 1
            with self.subTest(case=i), self.assertRaisesRegex(ValueError, "incomplete pairs"):
                matrix.validate_matrix(report, self.history)
        self.report["runs"][0]["comparisons"]["combined"]["pair_rows"][1]["iteration"] = 0
        with self.assertRaisesRegex(ValueError, "incomplete pairs"):
            matrix.validate_matrix(self.report, self.history)

    def test_single_nanosecond_miss_in_any_pair(self):
        for run in self.report["runs"]:
            for pair in run["comparisons"]["combined"]["pair_rows"]:
                # Preserve all optimistic summary flags and a high pooled gain.
                pair["baseline_ns"] = 1_500_000_000
        for run in self.report["runs"]:
            for pair in run["comparisons"]["combined"]["pair_rows"]:
                pair["baseline_ns"] = 1_299_999_999
                with self.subTest(tag=run["run"], iteration=pair["iteration"]), self.assertRaisesRegex(
                        ValueError, "below 30 percent"):
                    matrix.validate_matrix(self.report, self.history)
                pair["baseline_ns"] = 1_500_000_000

    def test_policy_change_even_when_all_runs_agree(self):
        for run in self.report["runs"]:
            run["policy_sha256"] = "0"*64
        with self.assertRaisesRegex(ValueError, "policy drift"):
            matrix.validate_matrix(self.report, self.history)

    def test_guard_output_and_four_distinct_workers(self):
        changes = [("guard", "other"), ("reference", dict(source="native_eager", output_digest="changed")),
                   ("token_mismatches", 1), ("compared_tokens", 0), ("ranks", dict(workers=[1, 1, 2, 3])),
                   ("ranks", dict(workers=[1, 2, 3])), ("verified", False)]
        for key, value in changes:
            report = deepcopy(self.report)
            report["runs"][2][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                matrix.validate_matrix(report, self.history)

    def test_bundled_python_is_data(self):
        with tempfile.TemporaryDirectory() as work:
            root = Path(work).resolve()
            bench = root / "bench"
            bench.mkdir()
            body = b"raise AssertionError('external checker ran')\n"
            for name in ("check23", "stable30"):
                (bench / (name+".py")).write_bytes(body)
            index = root / "SHA256SUMS"
            index.write_bytes((hashlib.sha256(body).hexdigest()+"  bench/check23.py\n").encode())
            with self.assertRaisesRegex(ValueError, "unexpected stable30 manifest"):
                matrix.audit(root)
            with patch.object(matrix, "INDEX_SHA", hashlib.sha256(index.read_bytes()).hexdigest()):
                matrix.verify_index(root)
                (bench / "check23.py").write_bytes(body + b"# changed\n")
                with self.assertRaisesRegex(ValueError, "changed artifact"):
                    matrix.verify_index(root)
            with patch.object(sys, "path", [str(bench)] + sys.path):
                for name in ("check23", "stable30"):
                    trusted = matrix.checker(name)
                    self.assertEqual(Path(trusted.__file__), matrix.BENCH / (name+".py"))


if __name__ == "__main__":
    unittest.main()
