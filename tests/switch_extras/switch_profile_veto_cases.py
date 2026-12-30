"""Reproduce the two priced target layouts with a veto in the prior study."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_profile_cycle_cases as fx

digest = fx.digest
cycle = fx.cycle


class Veto(fx.FundedFixture):
    def setUp(self):
        super().setUp()
        self.cfg = {
            c["config"]["dp"]: digest(c["config"]) for c in self.inputs["review"]["candidates"]
        }
        self.assertEqual(set(self.cfg), {1, 2})
        self.vetoes = [self.cfg[2]]

    def public_vetoes(self):
        return sorted(self.vetoes)

    def test_skip_vetoed_replica_and_charge_only_the_reviewed_alternative(self):
        with patch.object(cycle.ranking, "rank", wraps=cycle.ranking.rank) as rank:
            result = self.invoke(max_trials=1, max_sections=0)
        self.assertEqual([s["candidate"] for s in result["steps"]], [self.cfg[1]])
        # The last candidate has a negative screen and no successor to profile.
        self.assertEqual(result["action"], "screen_stopped")
        self.assertEqual(result["withheld_configs"], [self.cfg[2]])
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])
        self.assertFalse(self.meter.report()["pending"])
        settled = self.meter.report()
        call = rank.call_args_list[0]
        case, tuning = call.args[0], call.kwargs
        self.assertNotEqual(case["screen_allocation_sha256"], digest(self.allocation[0]["header"]))
        self.assertEqual(tuning["policy"]["cycle_vetoes"]["case_sha256"], digest(case))
        verify = cycle.veto.verify_dispatch
        verify(tuning, case, self.inputs["review_sha256"], self.book["quotes"])
        for field in ("erase", "redirect", "case", "review", "former", "traffic"):
            altered = deepcopy(tuning)
            alias = deepcopy(case)
            review = self.inputs["review_sha256"]
            if field == "erase":
                del altered["policy"]["cycle_vetoes"]
            elif field == "redirect":
                altered["policy"]["cycle_vetoes"]["public"] = [self.cfg[1]]
            elif field == "case":
                alias["target_replicas"] = False
            elif field in ("former", "traffic"):
                if field == "former":
                    alias["screen_allocation_sha256"] = digest(self.allocation[0]["header"])
                else:
                    alias["batch_timeout_ms"] = 2
                altered["policy"]["cycle_vetoes"]["case_sha256"] = digest(alias)
                altered["policy"]["case_sha256"] = digest(alias)
            else:
                review = digest("other review")
            with self.subTest(field=field), self.assertRaises(ValueError):
                verify(altered, alias, review, self.book["quotes"])
        # A newer veto can block future actions but may never reorder the paid trial.
        self.vetoes.append(self.cfg[1])
        replay = self.invoke(max_trials=0, max_sections=0, expected_sha256=result["screen_sha256"])
        self.assertEqual(replay["steps"], result["steps"])
        self.assertEqual(replay["withheld_configs"], sorted(self.vetoes))
        self.vetoes.remove(self.cfg[2])
        with self.assertRaisesRegex(ValueError, "lost cycle veto"):
            self.invoke(max_trials=1, max_sections=0, expected_sha256=result["screen_sha256"])
        self.assertEqual(settled, self.meter.report())
        self.assertEqual(self.calls, ["baseline", "screen_and_reprofile"])

    def test_all_vetoed_before_the_baseline(self):
        self.vetoes.append(self.cfg[1])
        result = self.invoke(max_trials=1, max_sections=0)
        self.assertEqual(result["action"], "review_previous_failure")
        self.assertFalse(self.calls or self.profiles)

    def test_paid_dispatch_without_any_veto_still_requires_exact_balance(self):
        self.vetoes = []
        with patch.object(cycle.ranking, "rank", wraps=cycle.ranking.rank) as rank:
            result = self.invoke(max_trials=1, max_sections=0)
        self.assertEqual(result["steps"][0]["candidate"], self.cfg[2])
        first = rank.call_args_list[0]
        case, tuning = first.args[0], first.kwargs
        self.assertNotIn("cycle_vetoes", tuning["policy"])
        verify = cycle.veto.verify_dispatch
        verify(tuning, case, self.inputs["review_sha256"], self.book["quotes"])
        changed = dict(case, screen_allocation_sha256=digest(self.allocation[0]["header"]))
        with self.assertRaisesRegex(ValueError, "paid screening grant"):
            verify(tuning, changed, self.inputs["review_sha256"], self.book["quotes"])

    def test_bad_public_source_never_opens_a_profile(self):
        self.vetoes.append(digest("different candidate"))
        with self.assertRaisesRegex(ValueError, "outside reviewed candidates"):
            self.invoke(max_trials=1, max_sections=0)
        self.assertFalse(self.calls or self.profiles)

    def test_fixed_and_public_vetoes_are_cumulative(self):
        prior = dict(withheld_configs=sorted([self.cfg[1], digest("older unrelated candidate")]))
        with patch.object(cycle, "_history", return_value=prior):
            result = self.invoke(max_trials=1, max_sections=0)
        self.assertEqual(result["withheld_configs"], sorted(self.cfg.values()))
        self.assertEqual(result["action"], "review_previous_failure")
        self.assertFalse(self.calls or self.profiles)


class Panel(unittest.TestCase):
    def test_public_failure_survives_fixed_feedback_and_replay(self):
        f = fx.billing_fx.fx.FinalDispatch()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.public_quality = lambda *a, **k: dict(veto=True, public_quality_pass=False)
        feedback = dict(veto=False, review_candidate=False, quality="missing")
        fixed = dict(action="need_quality", feedback=feedback, withheld_configs=[digest("fixed")])
        earlier = digest("earlier public")
        cfg = f.lab.fx.plan["preflight"]["profiles"]["configs"]["new_optimized"]

        def finish(**kw):
            return cycle._finish(
                f.root, f.root, f.job, f.job, f, dict(withheld_configs=[earlier]), kw
            )

        with (
            patch("switch_rank_runtime.make_factory", return_value=f.lab.fx.factory),
            patch.object(cycle, "_history", return_value=fixed),
        ):
            result = finish(max_sections=4)
            self.assertEqual(result["action"], "quality_veto")
            self.assertEqual(
                result["withheld_configs"], sorted([earlier, digest("fixed"), digest(cfg)])
            )
            self.assertTrue(result["feedback"]["veto"])
            self.assertTrue(result["feedback"]["public_quality_veto"])
            self.assertFalse(feedback["veto"])
            replay = finish(max_sections=0, expected_sha256=result["fixed_sha256"])
            self.assertEqual(replay, result)
            self.assertEqual(f.grants, ["open_register", *(["fixed"] * 4)])
