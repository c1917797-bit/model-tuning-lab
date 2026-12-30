"""Paired shape selection, native fallback and replacement-bottleneck checks."""

from copy import deepcopy
from pathlib import Path
import tempfile
import unittest

from switch_arrival_path_cases import audit, batch
import switch_arrival_replica_fixtures as replicas
import switch_arrival_shift_fixtures as shifts
from switch_arrival_site_fixtures import build
from switch_arrival_sites_cases import review, switch_patch


class ShapeReview(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_strongest_shape_reuses_gate_and_others_enter_original_forward(self):
        job, model, catalog = build(self, self.root, mode="dominant")
        rep = audit.replay(
            job,
            self.root,
            model_source=model,
            catalog=catalog,
            operator_out=self.root / "candidate",
        )
        self.assertFalse(rep["service_training"] or rep["performance_evidence"])
        data = rep["site_review"]
        self.assertEqual(data["action"], "cpu_patch_checked")
        panel = data["arms"]["control"]
        focus = panel["sites"][panel["primary_index"]]
        self.assertEqual(focus["shape"], [16, 64])
        self.assertEqual(focus["calls_per_round"], [4, 4, 4])
        self.assertEqual(focus["exclusive_removable_lower_ns"], 3 * 1_299_800)
        op = data["operator"]
        proof = op["fallback_check"]
        self.assertEqual(proof["selected_shape"], op["generation_task"]["shape"])
        self.assertEqual(proof["fallback_shapes"], [[8, 64]])
        self.assertEqual(proof["archive_sha256"], op["patch"]["archive_sha256"])
        self.assertTrue(proof["fallback_native_equal"] and proof["post_rollback_native_equal"])
        self.assertEqual((proof["hits"], proof["fallbacks"]), (2, 1))
        self.assertFalse(op["deployment_permitted"] or proof["performance_evidence"])

    def test_other_replica_shape_requires_fallback_but_contributes_no_time(self):
        job, model, _ = replicas.build(self, self.root, mode="other_shape")
        rep = audit.replay(job, self.root, model_source=model)
        data = rep["site_review"]
        self.assertTrue(data["generation_screen_pass"])
        self.assertNotIn("operator", data)
        self.assertEqual(data["fallback_shapes"], [[8, 64]])
        for panel in data["arms"].values():
            self.assertEqual(panel["signature_count"], 2)
            (site,) = panel["sites"]
            self.assertEqual(site["shape"], [16, 64])
            self.assertEqual(site["removable_lower_ns"], 3 * 1_679_600)
            self.assertEqual(site["calls"], 12)

    def test_shared_time_is_preserved_in_the_exclusive_counterfactual(self):
        job, model, _ = build(self, self.root)
        log = audit.Audit(self.root, job["screen"], 0, site=job["site"], model_source=model)
        log.add(batch(job), "treatment", 1)
        samples = log.results["treatment"]
        panel = review._panel(samples, audit._summarize(samples))
        (row,) = panel["sites"]
        self.assertEqual(row["shared_calls"], 8)
        self.assertGreater(row["removable_lower_ns"], 0)
        self.assertEqual(row["exclusive_removable_lower_ns"], 0)
        self.assertIn("shared_request_step", panel["blockers"])

    def test_signature_must_win_each_repeat_by_more_than_unclassified_time(self):
        samples = [dict(chain=dict(error_ns=5, unattributed_upper_ns=100))] * 3

        def scope(*values):
            rounds = [
                dict(removable_ns=v, removable_lower_ns=v - 10, upper_ns=v + 5) for v in values
            ]
            return dict(rounds=rounds, exclusive_rounds=rounds)

        stable = scope(850, 850, 850)
        self.assertEqual(review._primary([stable, scope(600, 600, 600)], samples), 0)
        # One reversal or one tie after the uncertainty allowance is enough.
        self.assertIsNone(review._primary([stable, scope(600, 1000, 600)], samples))
        self.assertIsNone(review._primary([stable, scope(600, 735, 600)], samples))
        self.assertEqual(review._primary([stable, scope(600, 734, 600)], samples), 0)

    def test_unrelated_native_signature_and_real_scopes_have_no_fixture_dispatch(self):
        native = dict(sha256=switch_patch.SOURCE, line=16, shape=[16, 64], dtype="float32")

        def options(shape, dtype, synthetic=True):
            capture = {"signatures": {"other": (shape, dtype)}}
            return review._fallbacks(native, {"control": [{"calls": capture}]}, {}, synthetic)

        self.assertEqual(options((8, 64), "float32"), [[8, 64]])
        self.assertIsNone(options((8, 64), "float32", False))
        self.assertIsNone(options((8, 64), "float16"))
        self.assertIsNone(options((8, 32), "float32"))
        self.assertIsNone(options((4097, 64), "float32"))

    def test_search_does_not_override_a_stop_or_promote_a_filtered_axis(self):
        case = {
            "baseline": {"tp": 2, "dp": 1, "graph": 0},
            "space": {"tp": [1, 2], "dp": [1], "graph": [0, 1]},
        }
        stop = {"action": "budget_review", "remaining": 0, "screen_budget": {"remaining_ns": 0}}
        stopped = audit._next_search(case, stop, ["tp"])
        self.assertEqual(stopped["status"], "planner_stop")
        self.assertEqual(stopped["remaining_card_ns"], 0)
        self.assertIsNone(stopped["request_sha256"])
        for updates, expected in [
            ({"tp": 1}, "axes_only"),
            ({"graph": 1}, "absent_from_shortlist"),
            ({"tp": 1, "graph": 1}, "joint_change"),
        ]:
            trial = dict(case["baseline"], **updates)
            decision = dict(
                action="screen",
                remaining=1,
                ranking=[dict(settings=trial, candidate="selected")],
                request=dict(treatment=trial, control=case["baseline"], candidate="selected"),
            )
            before = deepcopy(decision)
            summary = audit._next_search(case, decision, ["tp", "dp"])
            self.assertEqual(summary["status"], expected)
            self.assertEqual(summary["open_axes"], ["tp"])
            self.assertEqual(decision, before)
            self.assertFalse(summary["overrode_request"])
            decision["request"]["candidate"] = "unrelated"
            with self.assertRaisesRegex(ValueError, "planned comparison"):
                audit._next_search(case, decision, ["tp", "dp"])

    def test_fusion_shift_without_slowdown_recommends_only_the_new_axes(self):
        for mode, axes in (("communication", ["tp", "dp", "pp"]), ("launch", ["graph"])):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                job, model, catalog = shifts.build(self, root, mode=mode)
                report = audit.replay(
                    job, root, model_source=model, catalog=catalog, operator_out=root / "denied"
                )
                data = report["site_review"]
                self.assertEqual(report["change"]["post_dispatch_delta_ns"], [0] * 3)
                self.assertFalse(report["change"]["repeated_post_dispatch_regression"])
                self.assertEqual(report["change"]["review_axes"], [])
                self.assertEqual(data["action"], "inspect_replacement_bottleneck")
                self.assertFalse(data["generation_screen_pass"] or (root / "denied").exists())
                h = data["handoff"]
                self.assertEqual(h["next_family"], mode)
                self.assertEqual(h["gate_drop_lower_ns"], [1_150_280] * 3)
                self.assertEqual(h["inspect_axes"], axes)
                self.assertFalse(h["speedup_proven"] or h["causal"])
                search = report["next_search"]
                self.assertEqual(search["remaining_trials"], 3)
                self.assertEqual(search["selected_changes"], ["gdn"])
                self.assertEqual(search["matched_axes"], [])
                if mode == "communication":
                    self.assertEqual(search["status"], "axes_not_open")
                    self.assertEqual(search["open_axes"], [])
                else:
                    self.assertEqual(search["status"], "ranked_but_not_selected")
                    self.assertEqual(search["open_axes"], ["graph"])
                    self.assertEqual(search["ranked_matches"], 1)
                self.assertFalse(search["overrode_request"])
                for key in ("gate", "family", "shared"):
                    trend = deepcopy(report["change"])
                    panels = deepcopy(data["arms"])
                    drop = h["gate_drop_lower_ns"].copy()
                    if key == "gate":
                        drop[1] = 0
                    elif key == "family":
                        trend["family_delta_lower_ns"][2] = 0
                    else:
                        panels["control"]["blockers"].append("shared_request_step")
                    verdict = review._handoff(dict(change=trend), panels, drop, True)
                    self.assertFalse(verdict["repeated_shift"] or verdict["inspect_axes"])
