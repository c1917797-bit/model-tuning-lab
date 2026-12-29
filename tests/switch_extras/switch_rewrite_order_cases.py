"""Replay-only order checks on 357 original inputs and synthetic rank clocks.

The fixture stays a fixture. The explicit test wrapper below permits only the
existing replay gate. It does not change any preflight or receipt checks. No
engine runs, no batch is submitted and no performance receipt is produced.
"""

from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from switch_rewrite_history_fixtures import build

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_rewrite_capture as collector
    import switch_query_rewrite as workload


class RewriteOrder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with tempfile.TemporaryDirectory() as root:
            cls.plan, cls.chain, _ = build(Path(root))
        cls.prompts = workload.corpus()

    def setUp(self):
        self.assertEqual(self.plan["scope"], "fixture")
        self.assertEqual(len(self.prompts), 357)
        self.assertEqual([c["batch"] for c in self.plan["batches"]], [1, 5, 8, 16])
        self.assertTrue(collector.execution.required(self.plan))
        self.assertFalse(self.plan["preflight"]["engine_inputs_checked"])
        self.calls = []
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(sys, "path", [SCRIPTS, *sys.path]))
        # The synthetic monotonic clock of the old receipts has its own epoch.
        self.stack.enter_context(
            patch.object(collector, "time", SimpleNamespace(perf_counter_ns=lambda: 10**17))
        )

    def replay_only(self):
        original = workload._require_front_checks

        def check(plan, report, tail):
            self.assertEqual(plan["scope"], "fixture")
            self.assertTrue(report["rank_steps_checked"] and report["diagnostic_only"])
            return original(plan, report, tail, replay=True)

        self.stack.enter_context(patch.object(workload, "_require_front_checks", check))

    def try_next(self, *, supplement=False):
        def stop(name, spec, sid):
            self.calls.append(name)
            raise ValueError("fixture stops before activation")

        return collector.capture(
            self.plan,
            self.prompts,
            stop,
            prior=self.chain[0],
            prior_coverage=self.chain[1],
            main=self.chain[2] if supplement else None,
            section="coverage" if supplement else "batches",
        )

    def test_fixture_cannot_unlock_collection_by_default(self):
        with self.assertRaisesRegex(ValueError, "new-model fixed-batch checks failed"):
            self.try_next()
        self.assertFalse(self.calls)

    def test_both_old_best_stages_reach_first_callback_only_in_replay(self):
        self.replay_only()
        for supplement in (False, True):
            self.calls.clear()
            with self.subTest(supplement=supplement):
                with self.assertRaisesRegex(ValueError, "fixed batch failed"):
                    self.try_next(supplement=supplement)
                self.assertEqual(self.calls, ["old_best"])

    def test_failed_tail_blocks_changeover_even_in_replay(self):
        self.replay_only()
        group = self.chain[1]["batches"][-1]["rounds"][-1][-1]["groups"][-1]
        with patch.dict(group["requests"][0], finish="length"):
            with self.assertRaisesRegex(ValueError, "new-model fixed-batch checks failed"):
                self.try_next()
        with patch.dict(group["execution"], ranks=[]):
            with self.assertRaises(ValueError):
                self.try_next(supplement=True)
        self.assertFalse(self.calls)


if __name__ == "__main__":
    unittest.main()
