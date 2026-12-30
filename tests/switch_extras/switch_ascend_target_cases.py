"""Cross-model DP approval, reservation, and launch guards. No device claim."""

from copy import deepcopy
import unittest
from unittest.mock import patch

import switch_ascend_handoff_cases as fx
import switch_ascend_incumbent_host_cases as host_fx
import switch_ascend_review_cases as inventory

digest, handoff = fx.digest, fx.handoff
cal = handoff.calibration
host = cal.host


class Target(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Pair(fx.Transition):
            _class_cleanups = []

        cls.addClassCleanup(Pair.doClassCleanups)
        Pair.setUpClass()
        cls.f = Pair()
        cls.f.setUp()
        cls.addClassCleanup(cls.f.doCleanups)
        cls.f.control["limit_card_ns"] = 10**16
        cls.packet = handoff.prepare(**cls.f.args, max_candidates=2, target_replicas=True)

    def test_explicit_target_choice_can_coexist_with_a_different_incumbent(self):
        p = self.packet
        self.assertNotIn("target_replicas", self.f.args["draft"]["case"])
        self.assertTrue(p["case"]["target_replicas"] and p["old"]["coordinated_dp"])
        self.assertFalse(p["device_requested"])
        self.assertEqual([c["config"]["dp"] for c in p["contracts"]], [1, 2, 1, 2])
        for c in p["contracts"]:
            side, kwargs = handoff.launch_args(p, c, self.f.path)
            self.assertEqual("old_original" in kwargs, side == "source")
            self.assertEqual("old_best_evidence_sha256" in c, side == "source")
            rebuilt = cal.prepare(
                self.f.args[side],
                p["cohort"],
                image=p["image"],
                hardware_sha256=p["hardware_sha256"],
                **kwargs,
            )
            self.assertEqual(digest(rebuilt), digest(c))
            with self.assertRaises(ValueError):
                handoff.launch_args(p, dict(c, coordinated_dp=not c["coordinated_dp"]), self.f.path)
        self.assertTrue(all(c["config"]["pp"] == 1 for c in p["replica_choices"]["candidates"]))
        self.f.pair.f.pair.engine.assert_not_called()

    def test_target_mode_cannot_change_study_or_install_a_patch(self):
        p = self.packet
        case, image = p["case"], p["image"]
        for change in (
            dict(target_replicas=1),
            dict(coordinated_dp=True),
            dict(control_study="source"),
            dict(baseline=dict(case["baseline"], mtp=1)),
        ):
            with self.subTest(change=change), self.assertRaises(ValueError):
                cal.review.target_mode(dict(case, **change), image)
        with self.assertRaises(ValueError):
            cal.review.target_mode(case, image, digest("patch"))
        with self.assertRaises(ValueError):
            cal.review.target_mode(case, dict(versions=dict(vllm_ascend="0.29.0")))
        with self.assertRaises(ValueError):
            handoff.prepare(**self.f.args, target_replicas=1)

    def test_calibration_to_mixed_reservations_charges_both_frontiers(self):
        p = self.packet
        results = [
            dict(self.f.sample(i + 10, 400 + 2 * i, 401 + 2 * i), contract=deepcopy(c), original={})
            for i, c in enumerate(p["contracts"])
        ]
        for row in results:
            row["settlement"]["scope"] = "cpu_test"
        # Exercise admission against the fixture's independent layout approvals.
        catalog = dict(
            self.f.args["draft"]["catalog"],
            reviewed=True,
            auxiliary_layouts=self.f.control["bundle"]["auxiliary_layouts"],
        )

        def build():
            args = dict(
                expected_sha256=digest(p), results=results, result_pins=list(map(digest, results))
            )
            subject = handoff.assess(p, **args)["subject"]
            selection = dict(subject, reviewer_sha256=digest("fixture review"), reprofile_s=2)
            return handoff.draft(
                p,
                **args,
                selection=selection,
                selection_sha256=digest(selection),
                old_original=self.f.path,
                catalog=catalog,
            )

        with self.assertRaises(ValueError):
            build()
        # A local price double exercises assembly only. Real rates reject this evidence.
        with patch.object(cal, "rates", return_value=inventory._rates(4)):
            out = build()
            self.assertFalse(out["device_requested"] or out["performance_measured"])
            self.assertEqual(out["case"]["price"]["remaining_card_ns"], p["remaining_card_ns"] - 16)
            review = out["review"]
            self.assertEqual([c["config"]["dp"] for c in review["candidates"]], [2, 1])
            self.assertEqual(review["case_sha256"], digest(out["case"]))
            plans = host.dispatch.prepare(
                self.f.args["source"],
                self.f.args["target"],
                out["case"],
                catalog,
                review=review,
                review_sha256=digest(review),
            )
            self.assertEqual(len(plans["reserves"]["entries"]), 2)
            # Rebuild the exact paid shortlist from screening lengths. Check
            # both arms against the real budget attachment, not only the count.
            case, book = plans["screen_case"], plans["reserves"]
            space = host.dispatch.ranking._space(case, book)
            items = {digest(c): dict(settings=c) for c in space["candidates"]}
            self.assertEqual(set(items), set(book["quotes"]))
            self.assertEqual({i["settings"]["dp"] for i in items.values()}, {1, 2})
            host.dispatch.budget.attach(case, dict(scope="offline"), items, book)
            self.assertEqual(
                {key: item["rewrite_reserve"] for key, item in items.items()}, book["quotes"]
            )
            self.check_next_generation(plans["reserves"]["entries"])
            for index in (0, 1, 2, 3):
                c = results[index]["contract"]
                c["coordinated_dp"] = not c["coordinated_dp"]
                with self.subTest(index=index), self.assertRaises(ValueError):
                    build()
                c["coordinated_dp"] = not c["coordinated_dp"]
        self.f.pair.f.pair.engine.assert_not_called()

    def check_next_generation(self, entries):
        # A future intake supplies its own unmarked source template. Isolate
        # the previous verdict while rechecking the real plan and all locks.
        old = deepcopy(self.f.args["draft"]["case"])
        future = deepcopy(old)
        future["checkpoints"]["source"] = deepcopy(old["checkpoints"]["target"])
        inc = handoff.incumbent
        for entry in entries:
            plan = entry["plan"]
            cfg = plan["preflight"]["profiles"]["configs"]["new_optimized"]
            reports = plan["preflight"]["capacity"]
            self.assertEqual(reports["old_best"]["round_robin_arm"], "old_best")
            self.assertNotIn("round_robin_arm", reports["new_native"])
            self.assertEqual(
                reports["new_optimized"].get("round_robin_arm"),
                "new_optimized" if cfg["dp"] > 1 else None,
            )
            for winner in ("new_optimized", "new_native"):
                with patch.object(inc, "_replay", return_value=(winner, {})):
                    choice = inc._select(
                        plan,
                        {},
                        expected_sha256=digest(plan),
                        case=future,
                        old=old,
                        **self.f.pair.args,
                    )
                chosen = choice["old"]
                self.assertNotIn("target_replicas", chosen)
                self.assertIs(
                    chosen.get("coordinated_dp", False),
                    winner == "new_optimized" and cfg["dp"] > 1,
                )


class Lease(unittest.TestCase):
    def setUp(self):
        f = self.fixture = host_fx.Handoff()
        f.setUp()
        self.addCleanup(f.doCleanups)
        h = self.h = f.h
        h.target_replicas = True
        profiles = f.plan["preflight"]["profiles"]
        configs = profiles["configs"]
        self.cfg = configs["new_optimized"] = dict(configs["new_optimized"], tp=1, dp=2)
        h.case.update(target_replicas=True, baseline=deepcopy(configs["new_native"]))
        profiles["new"] = deepcopy(h.case)
        pin = host.candidate_identity(h.image, h.package_sha256, self.cfg, True)
        f.plan["arms"]["new_optimized"]["runtime_sha256"] = pin
        review = h.inputs["review"]
        review.update(
            case_sha256=digest(h.case),
            candidates=[dict(config=deepcopy(self.cfg), runtime_sha256=pin)],
        )
        h.inputs["review_sha256"] = h.billing.grant["review_sha256"] = digest(review)
        h.billing.pin = digest(h.billing.grant)
        h.bind_plan(f.plan, None)
        self.request = dict(
            control=h.case["baseline"], treatment=self.cfg, candidate=digest(self.cfg)
        )

    def trial(self, purpose, req):
        self.fixture.lease(purpose, "front")
        meter = self.h.billing
        meter.action = "screen_and_reprofile"
        meter.request.update(action=meter.action, request_sha256=digest(req))
        meter.active["request_sha256"] = digest(meter.request)

    def test_screen_and_reprofile_need_the_same_approved_candidate(self):
        h = self.h
        h.plan = None
        self.trial("screen", self.request)
        with patch.object(host, "_launch") as launch:
            with self.assertRaises(ValueError):
                h.start("new_native", self.cfg, True)
            h.bind_trial(self.request)
            for phase in ("screen", "reprofile"):
                self.trial(phase, self.request)
                h.start("new_native", self.cfg, True)
                kw = launch.call_args.kwargs
                self.assertEqual(kw["root"], h.roots["target"])
                self.assertTrue(kw["coordinated_dp"])
                for name, cfg in (
                    ("old_best", self.fixture.cfg),
                    ("new_native", dict(self.cfg, kv_cache_gib=7)),
                ):
                    with self.assertRaises(ValueError):
                        h.start(name, cfg, True)
                changed = dict(self.request, step=42)
                self.trial(phase, changed)
                with self.assertRaises(ValueError):
                    h.start("new_native", self.cfg, True)
            self.assertEqual(launch.call_count, 2)
            fraud = dict(self.cfg, kv_cache_gib=8)
            req = dict(self.request, treatment=fraud, candidate=digest(fraud))
            self.trial("screen", req)
            with self.assertRaisesRegex(ValueError, "unpriced"):
                h.bind_trial(req)

    def test_front_comparison_and_independent_quality_reject_wrong_plan_or_arm(self):
        h = self.h
        with patch.object(host, "_launch") as launch:
            for purpose, phase in (
                ("benchmark", "front"),
                ("benchmark", "comparison"),
                ("quality", "comparison"),
            ):
                self.fixture.lease(purpose, phase)
                h.start("new_optimized", self.cfg, True)
                self.assertTrue(launch.call_args.kwargs["coordinated_dp"])
                with self.assertRaises(ValueError):
                    h.start("new_native", self.cfg, True)
                with self.assertRaises(ValueError):
                    h.start("new_optimized", dict(self.cfg, dp=1, tp=2), True)
                if phase == "front":
                    with self.assertRaises(ValueError):
                        h.start("old_best", self.fixture.cfg, True)
            self.assertEqual(launch.call_count, 3)
            h.inputs["review"]["candidates"].clear()
            with self.assertRaises(ValueError):
                h.start("new_optimized", self.cfg, True)

    def test_aggregate_capacity_does_not_hide_an_overfull_replica(self):
        cfg = dict(self.cfg, max_num_batched_tokens=10, prefill_chunk=10)
        host._profile_capacity([[1] * 5, [2] * 5, [3] * 5, [4] * 5], cfg, True)
        with self.assertRaises(ValueError):
            host._profile_capacity([[1] * 6, [2] * 4, [3] * 6, [4] * 4], cfg, True)
