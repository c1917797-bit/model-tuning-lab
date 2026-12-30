"""Cross-check retest selection independently of the optimizer and preserve every workload row."""

from copy import deepcopy
from itertools import combinations
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_feasible_audit as audit
    import switch_feasible_review as review


class FeasibleAudit(unittest.TestCase):
    def test_exact_cost_and_overlapping_obligations(self):
        tags = {
            (1, 5): ["b1", "retry"],
            (1, 6): ["b1", "reverse", "disagree"],
            (1, 10): ["b1", "disagree"],
            (5, 6): ["b5", "reverse", "negative"],
            (8, 8): ["b8", "winner"],
            (16, 8): ["b16", "negative"],
        }
        keys = sorted(tags)
        required = {tag for labels in tags.values() for tag in labels}
        allowed = [
            s
            for n in range(1, len(keys) + 1)
            for s in combinations(keys, n)
            if {tag for k in s for tag in tags[k]} == required
        ]
        for gap in (1, 0, -1):
            # Well above float's exact-integer range. Never round costs to milliseconds.
            prices = dict.fromkeys(keys, 2**55)
            prices[1, 6] += gap

            def objective(s):
                return sum(prices[k] for k in s), sum(1 << keys.index(k) for k in s)

            best = min(allowed, key=objective)
            self.assertEqual(list(best), audit.minimum(tags, prices))
            self.assertEqual((1, 6) in best, gap <= 0)
            self.assertEqual(len(best), 5)

    def test_reject_incomplete_or_zero_prices(self):
        for prices in ({}, {1: 0}, {1: False}, {1: 0.1}, {1: 1, 2: 4}):
            with self.assertRaises(ValueError):
                audit.minimum({1: ["a"]}, prices)

    def test_business_matrix_is_mandatory_even_for_a_negative_cpu_screen(self):
        original = audit.rewrite.inspect()
        matrix = audit.workload(original)["fixed_batch_matrix"]
        self.assertEqual(
            [(r["batch"], r["padding"]) for r in matrix], [(1, 0), (5, 3), (8, 3), (16, 11)]
        )
        for row in matrix:
            self.assertEqual((row["required_main"], row["required_tail"]), (320, 37))
            for arm in ("new_native", "old_best"):
                self.assertEqual(row[arm], {"status": "unmeasured"})
        for mutate in (
            lambda d: d["fixed_batch_matrix"].pop(),
            lambda d: d.update(rows=335),
            lambda d: d.update(dataset_sha256="0" * 64),
            lambda d: d["fixed_batch_matrix"][1].update(required_tail=0),
            lambda d: d["fixed_batch_matrix"][2]["new_native"].update(status="measured"),
        ):
            fake = deepcopy(original)
            mutate(fake)
            with self.assertRaises(ValueError):
                audit.workload(fake)

    def test_partial_clock_reuse_and_process_alias(self):
        workers = {
            m: dict(pid=i + 1, rows=[{"stamps": [10 * i, 10 * i + 1]}])
            for i, m in enumerate(review.MODES)
        }
        plan = {"modes": list(review.MODES)}
        old = {"direct0": dict(rows=[{"stamps": [20, 21]}])}
        with patch.object(audit.audit, "collect", return_value={}):
            with self.assertRaisesRegex(ValueError, "reused CPU clocks"):
                audit.summarize(plan, workers, {}, old, {})
            workers["direct1"]["pid"] = workers["direct0"]["pid"]
            with self.assertRaisesRegex(ValueError, "reused CPU process"):
                audit.summarize(plan, workers, {}, old, {})

    def test_state_failure_prevents_opening_timing_process(self):
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "delivery").mkdir()
            with (
                patch.object(review.parent, "_child", return_value={}) as child,
                patch.object(review.parent.audit, "collect", side_effect=ValueError("drift")),
            ):
                with self.assertRaisesRegex(ValueError, "drift"):
                    review.measure(folder, folder, {}, {})
            self.assertEqual(child.call_count, 1)
            self.assertEqual(child.call_args.args[-1], review.CHECK)
            self.assertFalse(child.call_args.args[1].exists())


if __name__ == "__main__":
    unittest.main()
