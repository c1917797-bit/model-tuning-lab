"""A changed speed objective does not fix a verified answer mismatch."""

import unittest

import switch_transfer_state_cases as states
from switch_holdout_cases import digest


class QualityVeto(unittest.TestCase):
    def setUp(self):
        self.fx = states.CheckpointEvidence()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)

    def assert_held(self, key, **options):
        item, decision = self.fx.plan(key, **options)
        self.assertEqual(item["memory"]["route"], "avoid")
        self.assertEqual(decision["action"], "no_candidate")
        self.assertEqual([r["id"] for r in item["memory"]["evidence"]], [key])
        self.assertIsNone(item["transfer"])

    def assert_untried(self, key, **options):
        item, decision = self.fx.plan(key, **options)
        self.assertEqual(decision["action"], "screen")
        self.assertEqual(item["memory"]["evidence"], [])
        self.assertIsNone(item["transfer"])

    def test_quality_veto_survives_each_changed_performance_limit(self):
        failed = self.fx.add(1, "Target", "new", bad=True)
        for enabled in (False, True):
            self.assert_held(failed, allow_transfer=enabled)
            for change in (
                dict(ttft_ratio=1.01),
                dict(tpot_ratio=1.01),
                dict(throughput_ratio=0.99),
            ):
                with self.subTest(transfer=enabled, **change):
                    self.assert_held(failed, allow_transfer=enabled, **change)

    def test_new_execution_or_references_do_not_inherit_the_rejection(self):
        failed = self.fx.add(1, "Target", "new", bad=True)
        for change in (
            dict(weights_sha256=digest("replacement")),
            dict(implementation="updated"),
            dict(references=[digest("new answers")]),
            dict(tokenizer_bundle_sha256=digest("replacement")),
            dict(runtime_sha256=digest("replacement")),
        ):
            with self.subTest(field=next(iter(change))):
                self.assert_untried(failed, ttft_ratio=1.01, **change)

    def test_diagnosis_and_absolute_speed_goals_cannot_repair_answers(self):
        failed = self.fx.add(1, "Target", "new", bad=True)
        case = self.fx.data.cases[failed]
        self.fx.f.profile["dominant"] = "compute"
        self.assert_held(failed)
        case["baseline_goals"] = [
            dict(
                workload_sha256=digest(w),
                max_ttft_ms=10,
                max_tpot_ms=10,
                min_throughput_tps=5,
            )
            for w in case["workloads"]
        ]
        self.assert_held(failed, ttft_ratio=1.01)

    def test_inactive_chunk_placeholders_do_not_remove_the_veto(self):
        self.fx.f.case["chunked_prefill"] = False
        failed = self.fx.add(1, "Target", "new", bad=True)
        case = self.fx.data.cases[failed]
        case["baseline"]["prefill_chunk"] = 512
        self.fx.f.cfg["prefill_chunk"] = 4096
        self.assert_held(failed, allow_transfer=False, tpot_ratio=1.1)
        case["chunked_prefill"] = True
        self.assert_untried(failed, allow_transfer=False, tpot_ratio=1.1)

    def test_holdout_and_planner_share_the_gate_without_future_leakage(self):
        self.fx.add(1, "Other", "source")
        failed = self.fx.add(2, "Target", "new", bad=True, review=3)
        self.fx.f.policy["ttft_ratio"] = 1.01
        target = self.fx.add(4, "Target", "new")
        early, _ = self.fx.plan(target, before="2026-11-03")
        self.assertNotEqual(early["memory"]["route"], "avoid")
        late, decision = self.fx.plan(target)
        self.assertEqual(decision["action"], "no_candidate")
        self.assertEqual([x["id"] for x in late["memory"]["evidence"]], [failed])
        trial = self.fx.data.report()["trials"][-1]
        self.assertEqual(trial["source_audit"][failed], "target_veto")
        self.assertEqual(trial["target_vetoes"], [failed])
        self.assertFalse(trial["attempts"]["calibrated"])

    def test_matching_answers_with_only_a_performance_failure_keep_exact_scope(self):
        # 160 ms control vs 200 ms treatment gives a throughput ratio of 0.8.
        failed = self.fx.add(1, "Target", "new", ms=200)
        for enabled in (False, True):
            self.assert_held(failed, allow_transfer=enabled)
            self.assert_untried(failed, allow_transfer=enabled, throughput_ratio=0.8)
