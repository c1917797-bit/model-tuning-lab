"""Exercise numerical reuse behind real selectors and replayed synthetic receipts."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import switch_rewrite_shadow_cases as shadow
import switch_screen_prefix_cases as paid

rank = paid.paid.rank
SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_adaptive_gp as solver


class ForecastShadow(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Adaptive(paid.Repricing):
            @classmethod
            def build_prefix(cls, scales):
                cls.f.policy["adaptive_gp"] = True
                return super().build_prefix(scales)

        cls.fixture = Adaptive
        cls.addClassCleanup(Adaptive.doClassCleanups)
        Adaptive.setUpClass()

    def setUp(self):
        path = patch.object(sys, "path", [SCRIPTS, *sys.path])
        path.start()
        self.addCleanup(path.stop)
        wrapped = patch.object(solver, "search", wraps=solver.search)
        self.solve = wrapped.start()
        self.addCleanup(wrapped.stop)

    def replay(self, source=None, **options):
        audit = {}
        result = self.fixture.replay(
            self.fixture.source if source is None else source,
            _review_audit=audit,
            before="2025-01-03",
            **options,
        )
        self.assertFalse(audit["diverged"])
        self.assertTrue(all(draw["change"] == "same" for draw in audit["draws"]))
        return result, audit

    def test_equal_review_shadow_shares_one_solve_but_audit_designs_do_not(self):
        numerical = {}
        result, audit = self.replay(_decision_audit=numerical)
        self.assertEqual(len(audit["draws"]), 3)
        self.assertEqual(result["decision"]["method"], "two")
        self.assertFalse(audit["draws"][-1]["ranking_changed"])
        self.assertEqual(
            [
                (
                    c.kwargs.get("seed", 7),
                    c.kwargs.get("draws", 128),
                    c.kwargs.get("refinement", False),
                )
                for c in self.solve.call_args_list
            ],
            [(7, 128, False), (31, 128, False), (53, 256, True)],
        )
        self.assertEqual(len(numerical["runs"]), 3)
        self.assertEqual(self.replay(), (result, audit))
        self.assertEqual(self.solve.call_count, 4)  # a fresh default plan has its own replay

    def test_cached_draw_still_debits_retry_and_verifies_review_and_receipts(self):
        replay = rank.ForecastReplay()
        actual, _ = self.replay(_forecasts=replay)
        previous = actual["decision"]
        source = deepcopy(self.fixture.source)
        interruption = paid.interrupt(previous["request"], source["leases"][-1]["end_ns"] + 1, 4)
        source["screen_failures"].append(interruption)
        blocked = set()
        retry, audit = self.replay(source, _forecasts=replay, _blocked=blocked)
        step = retry["decision"]
        self.assertEqual((self.solve.call_count, replay.misses, replay.hits), (1, 1, 5))
        self.assertEqual(len(audit["draws"]), 4)
        self.assertEqual(audit["draws"][-1]["interrupted_ns"], 4)
        self.assertEqual(step["remaining"], previous["remaining"] - 1)
        self.assertEqual(
            step["screen_budget"]["remaining_ns"], previous["screen_budget"]["remaining_ns"] - 4
        )
        self.assertEqual(step["request"][paid.prefix.PREFIX], paid.digest(source))
        self.assertIn(interruption["sample_proofs"][0], blocked)
        with patch.dict(interruption, reviewed_ns=interruption["end_ns"]):
            with self.assertRaisesRegex(ValueError, "released and reviewed"):
                self.replay(source, _forecasts=replay)
        tampered = deepcopy(self.fixture.history)
        tampered[-1]["request_sha256"] = paid.digest("different")
        with self.assertRaises(ValueError):
            self.replay(history=tampered, _forecasts=replay)
        self.assertEqual(self.solve.call_count, 1)

    def test_held_layout_changes_shadow_successors_and_eligibility(self):
        f = shadow.FixedPrefixComparison()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.pool({n: (3, 5) for n in (128, 256, 512, 1024)}, held=512)
        f.f.policy.update(adaptive_gp=True, objective=rank.EFFICIENCY)
        audit = shadow.shadow(f.recall, calibration=True)
        for _ in range(2):
            selected = f.choose(True)
            audit.capture(selected, lambda: f.choose(False, audit))
            f.miss(selected)
            audit.advance(f.rows[-1])
        replay = rank.ForecastReplay()

        def choose(recall, history=audit.history):
            return rank.select(
                f.f.case,
                f.items,
                f.f.profile,
                f.f.policy,
                f.rows,
                gp_history=history,
                rewrite_recall=recall,
                _forecasts=replay,
            )

        reviewed = choose(f.recall)
        audit.capture(reviewed, lambda: choose(None))
        self.assertEqual(audit.summary()["draws"][-1]["change"], "method_only")
        self.assertEqual([len(c.args[2]) for c in self.solve.call_args_list], [1, 2])
        self.assertEqual(choose(f.recall), reviewed)
        self.assertEqual(replay.hits, 1)
        # A terminal quote for an unselected layout still enters the policy.
        price = f.items[f.keys[512]]["rewrite_reserve"]
        with patch.dict(price, total_ns=price["total_ns"] + 1):
            choose(None)
        self.assertEqual(self.solve.call_count, 3)
        # Even with insufficient residuals the audit includes a raw forecast.
        # A plain run must not inherit it from the cached audited run.
        self.assertIn("raw_gp", reviewed["ranking"][0])
        self.assertNotIn("raw_gp", choose(f.recall, None)["ranking"][0])
        self.assertEqual(self.solve.call_count, 4)
        bad = deepcopy(audit.history)
        bad[-1]["evidence"] = paid.digest("unrelated")
        with self.assertRaisesRegex(ValueError, "forecasts for the verified prefix"):
            choose(None, bad)
        self.assertEqual((replay.hits, replay.misses), (1, 4))


if __name__ == "__main__":
    unittest.main()
