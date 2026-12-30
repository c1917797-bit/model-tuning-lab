"""Reconcile synthetic fixed-width clocks without granting a production result."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_rewrite_history_fixtures as fx

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_large_metrics as large


class LargeMetrics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(ROOT / "scripts"))
        cls.addClassCleanup(sys.path.pop, 0)
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.plan, cls.chain, cls.bill = fx.build(Path(tmp.name))

    def test_completed_chain_keeps_incumbent_regression_out_of_production_matrix(self):
        result = large.assess(self.plan, self.chain, self.bill)
        self.assertEqual(result["status"], "diagnostic_only")
        self.assertFalse(result["passed"] or result["veto"])
        self.assertIn("old_best.batch16.regression.requests_per_s", result["reasons"])
        self.assertEqual([x["batch"] for x in result["checks"]], [1, 5, 8, 16] * 2)
        for check in result["checks"][:-1]:
            self.assertTrue(check["passed"], check["reasons"])
        last = result["checks"][-1]
        self.assertEqual(last["control"], "old_best")
        self.assertEqual(last["median_requests_ratio"], 0.5)
        self.assertEqual(last["pooled_requests_ratio"], 0.5)
        self.assertEqual(result["observation"]["receipts"], list(map(fx.tasks.digest, self.chain)))
        self.assertEqual(result["observation"]["control"], "old_best")
        self.assertEqual(result["observation"]["task_sha256"], self.bill["task_sha256"])
        for width in result["fixed_batch_matrix"]:
            self.assertEqual((width["required_main"], width["required_tail"]), (320, 37))
            for name in ("new_native", "old_best"):
                self.assertEqual(width[name]["status"], "unmeasured")

    def test_first_pair_failure_survives_without_fabricating_old_results(self):
        first = deepcopy(self.chain[:2])
        for pair in first[0]["batches"][1]["rounds"]:
            for arm in pair:
                if arm["name"] == "new_native":
                    for group in arm["groups"]:
                        for row in group["requests"]:
                            row["visible_ns"][0] = row["first_ns"] = group["start_ns"] + 1_000_000
        ledger = fx.tasks.closed(fx.paid.example_ledger(self.plan, first))
        limit = self.bill["limit_ns"]
        args = dict(price=self.bill["price"], limit_ns=limit, ledger=ledger)
        manifest = fx.tasks.register(dict(args, plan=self.plan), limit)
        args.update(task_manifest=manifest, task_sha256=fx.tasks.digest(manifest))
        result = large.assess(self.plan, first, args)
        self.assertEqual(len(result["observation"]["receipts"]), 2)
        self.assertEqual(len(result["checks"]), 4)
        self.assertIn("new_native.batch5.regression.ttft_p95_ms", result["reasons"])
        self.assertIn("front_failed", result["reasons"])
        self.assertIn("missing_old_best", result["reasons"])
        self.assertFalse(result["passed"] or result["veto"])

    def test_missing_partial_cpu_and_relabelled_summaries(self):
        missing = large.assess(None, None, None)
        self.assertFalse(missing["passed"])
        self.assertEqual(missing["status"], "missing")
        self.assertIsNone(missing["observation"])
        for receipts in (self.chain[:1], self.chain[:3], [True, True], self.chain[::-1]):
            with self.assertRaises(ValueError):
                large.assess(self.plan, receipts, self.bill)
        with self.assertRaises(ValueError):
            large.assess(dict(self.plan, scope="cpu_diagnostic"), self.chain, self.bill)
        with self.assertRaises(ValueError):
            large.assess(self.plan, self.chain, None)

    def test_exact_strict_gate_no_warmups_and_no_rate_substitution(self):
        n = 2**59

        def arm(spans):
            return dict(
                runs=[dict(requests=320, measured_ns=x) for x in spans],
                warmups=[dict(requests=320, measured_ns=1)],
            )

        cases = [
            ([n, n, n], ["median_tie.requests_per_s", "pooled_tie.requests_per_s"]),
            ([n - 1, n - 1, n + 2], ["pooled_tie.requests_per_s"]),
            ([n - 1, n, n], ["median_tie.requests_per_s"]),
            ([n - 1, n - 1, n + 3], ["pooled_regression.requests_per_s"]),
            ([n - 1] * 3, []),
        ]
        for times, reasons in cases:
            row = dict(
                arms=dict(new_native=arm([n] * 3), new_optimized=arm(times)),
                batch=1,
                same_tokenizer=True,
                reasons=[],
            )
            checked = large._check("new_native", row, None)
            self.assertEqual(checked["reasons"], reasons)
            self.assertEqual(checked["passed"], not reasons)


if __name__ == "__main__":
    unittest.main()
