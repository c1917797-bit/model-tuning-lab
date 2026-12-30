"""27B CPU-only contract tests for mixed releases alongside independent fixed widths."""

from copy import deepcopy
import unittest

import switch_ascend_onboard_cases as onboard
import switch_ascend_arrival_cycle_cases as cycle

digest = onboard.digest
search = onboard.ob.pair.search
capacity = search.capacity
prep = onboard.ob.pair.prep


class Offer(unittest.TestCase):
    def setUp(self):
        f = self.fixture = onboard.Onboard()
        self.addCleanup(f.doCleanups)
        f.setUp()
        f.replica_space()
        f.policy["space"]["prefill_chunk"] = [512, 1024]
        self.policy = f.policy
        for i, w in enumerate(self.policy["workloads"]):
            w.update(input_tokens=192 - 32 * i, output_tokens=16 + 4 * i, weight=1 + i)
        self.policy.update(
            batch_timeout_ms=2.5,
            traffic=[
                dict(
                    workload_sha256=digest(w),
                    concurrency=w["batch"],
                    cache_hit_rate=0,
                    arrivals_ms=[(i + 1) * (j // 2) for j in range(w["batch"])],
                )
                for i, w in enumerate(self.policy["workloads"])
            ],
        )

    def test_arrival_changes_do_not_relabel_fixed_widths_or_the_source(self):
        frozen = deepcopy(self.policy)
        first = self.fixture.run_pair()
        self.assertEqual(self.policy, frozen)
        self.policy["traffic"][1]["arrivals_ms"][-1] += 160.5
        second = self.fixture.run_pair()
        self.assertNotEqual(first["case_sha256"], second["case_sha256"])
        self.assertEqual(first["case"]["traffic"], frozen["traffic"])
        for name in ("old", "source_control"):
            self.assertEqual(first[name], second[name])
        self.assertNotIn("traffic", first["old"])
        for d in (first, second):
            self.assertEqual(d["action"], "review_inputs")
            self.assertFalse(d["reviewed"] or d["device_requested"] or d["timing_measured"])
            self.assertEqual(d["target_replica_preview"]["status"], "review_required")
            self.assertEqual({cfg["dp"] for cfg in d["treatments"]}, {1})
            self.assertEqual(
                d["capacity"]["new"]["screen_traffic_sha256"], capacity.screen_trace(d["case"])
            )
            self.assertNotIn("screen_traffic_sha256", d["capacity"]["old"])
        for arm in ("old", "new"):
            a, b = [d["capacity"][arm]["fixed_batches"] for d in (first, second)]
            self.assertEqual(a, b)
            self.assertEqual((a["rows"], a["main"], a["tail"]), (357, 320, 37))
            self.assertEqual(a["padding"], [0, 3, 3, 11])
        self.assertNotEqual(
            first["target_control"]["screen_sha256"], second["target_control"]["screen_sha256"]
        )
        self.fixture.engine.assert_not_called()

    def test_invalid_traffic_fails_before_weight_inventory(self):
        for fault in (
            "warm",
            "order",
            "unknown",
            "late",
            "timeout",
            "orphan",
            "empty",
            "identity",
            "slots",
        ):
            p = deepcopy(self.policy)
            row = p["traffic"][1]
            if fault == "warm":
                row["cache_hit_rate"] = 0.1
            elif fault == "order":
                row["arrivals_ms"].reverse()
            elif fault == "unknown":
                row["weights"] = []
            elif fault == "late":
                row["arrivals_ms"][-1] = 600000
            elif fault == "timeout":
                p["batch_timeout_ms"] = -1
            elif fault == "orphan":
                del p["traffic"]
            elif fault == "empty":
                p["traffic"] = None
            elif fault == "identity":
                p["workloads"][1]["weight"] += 1
            else:
                row["concurrency"] += 1
                row["arrivals_ms"].append(100)
            self.fixture.policy = p
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.fixture.run_pair()
        self.fixture.inventory.assert_not_called()
        self.fixture.engine.assert_not_called()

    def test_unbound_target_or_repurposed_trace_is_rejected(self):
        case = self.fixture.run_pair()["case"]
        root = self.fixture.roots["target"]
        manifest = self.fixture.infos[root]
        capacity.check_target(case, manifest)
        with self.assertRaises(ValueError):
            capacity.check_target(case, dict(manifest, weights_sha256=digest("other")))
        for key in (
            "arrival_steps",
            "arrival_path",
            "arrival_tail",
            "speculation",
            "control_study",
            "hypic_replay",
        ):
            with self.subTest(key=key), self.assertRaises(ValueError):
                capacity.fixed_profile(dict(case, **{key: True}))
        with self.assertRaisesRegex(ValueError, "standalone"):
            capacity.inspect({}, {}, case, case["baseline"])


class ReviewedTraffic(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        f = cycle.TimedSwitch()
        cls.addClassCleanup(f.doCleanups)
        f.setUp()
        cls.book = f.book
        cls.fixture = f
        cls.case = dict(f.inputs["case"], rewrite_reserves_sha256=digest(f.book))
        cls.budget = cycle.fx.cycle.dispatch.budget

    def test_deadline_rejects_even_the_last_nanosecond_before_spending(self):
        f = self.fixture
        last_ms = max(row["arrivals_ms"][-1] for row in self.case["traffic"])
        self.assertEqual(last_ms, 150)
        for timeout in (0.149, 0.150, 0.1500000009):
            with (
                self.subTest(timeout=timeout),
                self.assertRaisesRegex(ValueError, "before baseline"),
            ):
                f.invoke(max_trials=1, timeout_s=timeout)
        self.assertFalse(f.calls or f.profiles)
        self.assertEqual(f.meter.report()["settlements"], 0)
        self.assertTrue(cycle.fx.cycle.traffic.fits_window(self.case, 0.150000001))

    def test_timing_contract_survives_summary_and_repair(self):
        for entry in self.book["entries"]:
            plan = entry["plan"]
            prep.check(plan, execution=True)
            pre = plan["preflight"]
            self.assertTrue(prep.summary(plan)["feasible"])
            self.assertNotIn("traffic", pre["profiles"]["old"])
            self.assertNotIn("screen_traffic_sha256", pre["capacity"]["old_best"])
            for arm in ("new_native", "new_optimized"):
                raw, cfg = prep._layout(pre["profiles"], arm)
                proof = pre["capacity"][arm]
                self.assertEqual(proof["screen_case_sha256"], digest(raw))
                self.assertEqual(proof["case_sha256"], digest(capacity.fixed_profile(raw)))
                self.assertEqual(proof["screen_traffic_sha256"], capacity.screen_trace(self.case))
                self.assertEqual(proof["requests"], 357)
                self.assertEqual([b["batch"] for b in proof["batches"]], [1, 5, 8, 16])
                self.assertFalse(capacity.routed(raw, arm))
                if cfg["dp"] > 1:
                    self.assertEqual(proof["round_robin_arm"], arm)
            broken = deepcopy(entry)
            broken["plan"]["preflight"]["capacity"]["new_native"]["screen_traffic_sha256"] = digest(
                "other"
            )
            broken["price"]["plan_sha256"] = digest(broken["plan"])
            with self.assertRaisesRegex(ValueError, "screening trace"):
                self.budget.cost.estimate(**broken)

    def test_old_book_cannot_redirect_traffic_or_restore_generic_candidates(self):
        configs = search.screening_space(self.case, self.book)["candidates"]
        self.assertEqual({cfg["dp"] for cfg in configs}, {1, 2})
        for fault in ("arrival", "timeout", "erase", "weight"):
            current = deepcopy(self.case)
            if fault == "erase":
                del current["traffic"]
                current.pop("batch_timeout_ms", None)
            elif fault == "arrival":
                current["traffic"][1]["arrivals_ms"][-1] += 3
            elif fault == "timeout":
                current["batch_timeout_ms"] = 7
            else:
                current["workloads"][1]["weight"] += 1
                current["traffic"][1]["workload_sha256"] = digest(current["workloads"][1])
            with self.subTest(fault=fault):
                with self.assertRaisesRegex(ValueError, "priced target screening"):
                    search.screening_space(current, self.book)
                items = {digest(c): dict(settings=c) for c in configs}
                with self.assertRaisesRegex(ValueError, "priced target screening"):
                    self.budget.attach(current, dict(scope="offline"), items, self.book)
                self.assertTrue(all("rewrite_reserve" not in item for item in items.values()))
