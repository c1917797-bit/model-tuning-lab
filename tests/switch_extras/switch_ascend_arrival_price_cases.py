"""Cold arrival pricing over the local byte tokenizer and memory-only calibration workers."""

from copy import deepcopy
from fractions import Fraction
import math
import unittest
from unittest.mock import patch

import switch_ascend_calibration_review_cases as review

cal, digest, fx = review.cal, review.digest, review.fx


class Pricing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        class Fixture(review.Draft):
            _class_cleanups = []

        Fixture.setUpClass()
        cls.addClassCleanup(Fixture.doClassCleanups)
        cls.fixture = Fixture
        c = cls.example = Fixture.example
        c.config = dict(c.bundle["case"]["baseline"], max_num_batched_tokens=8192)
        case = deepcopy(c.bundle["case"])
        texts = []
        for i, w in enumerate(case["workloads"]):
            w.update(input_tokens=3 + i, output_tokens=8 + i)
            texts.extend("x" + str(j).zfill(i + 2) for j in range(w["batch"]))
        case["traffic"] = fx.cohort.traffic.distribution(case)
        case["batch_timeout_ms"] = 0.125
        for row in case["traffic"]:
            row["arrivals_ms"] = [j**2 + 0.5 for j in range(row["concurrency"])]
        # The last release on the shared clock is not the final row of the final class.
        case["traffic"][0]["arrivals_ms"] = [4321.125]
        c.bundle = fx.cohort.build(c.root / "new", texts, case=case)
        c.options = dict(c.options, expected_cohort_sha256=digest(c.bundle))

    def test_fixed_calibration_to_single_clock_quote(self):
        traffic = fx.cohort.traffic
        draft = self.fixture()
        draft.setUp()
        self.addCleanup(draft.doCleanups)
        self.addCleanup(draft.example.doCleanups)
        with self.assertRaisesRegex(ValueError, "Ascend calibration"):
            draft.draft()
        for i, result in enumerate(draft.results):
            c, raw, lease = result["contract"], result["original"], result["lease"]
            self.assertEqual(c["scripts"]["traffic"], cal.script_id("switch_traffic.py"))
            self.assertEqual([len(g["requests"]) for g in raw["groups"]], [1, 5, 8, 16])
            end = max(row["end_ns"] for row in raw["groups"][-1]["requests"])
            self.assertEqual(draft.prices[c["name"]][-1]["release_ns"], lease["end_ns"] - end)
            self.assertEqual(result["settlement"]["scope"], "cpu_test")
            result["settlement"]["allocation_sha256"] = digest(["isolated fixture", i])
        # Isolate pure quote arithmetic. CPU grants never pass the production rate gate.
        with patch.object(
            cal, "rates", side_effect=lambda r, **kw: draft.prices[r["contract"]["name"]]
        ):
            doc = draft.draft()
            case = doc["case"]
            self.assertEqual(doc["review"]["case_sha256"], digest(case))
            self.assertEqual(case["traffic"], draft.case["traffic"])
            self.assertFalse(doc["performance_measured"] or doc["device_requested"])
            price, cfg = case["price"], self.example.config
            rates = [draft.prices[k] for k in ("new_native", "new_optimized")]
            startup = max(r["startup_ns"] + r["release_ns"] for arm in rates for r in arm)
            gaps = max(sum(r["group_ns"] for r in arm) for arm in rates)
            self.assertEqual(price["setup_s"], math.ceil(Fraction(startup + gaps, 10**9)))
            inputs = sum(n * (3 + i) for i, n in enumerate(cal.WIDTHS))
            outputs = sum(n * (8 + i) for i, n in enumerate(cal.WIDTHS))
            span = Fraction(4321125, 10**6)
            per_arm = (
                Fraction(inputs, min(r["prefill_tps"] for arm in rates for r in arm))
                + Fraction(outputs, min(r["decode_tps"] for arm in rates for r in arm))
                + price["setup_s"]
                + span
            )
            for repeats in (3, 5):
                # Both 2-card arms, one extra warmup each. Only one 2-card reprofile.
                expected = per_arm * 4 * (1 + repeats) + 2 * draft.selection["reprofile_s"]
                self.assertEqual(traffic.quote_ns(case, cfg, repeats), math.ceil(expected * 10**9))
            # A matching change on both target calibrations is still a mismatch to the trace.
            for row in draft.results[1:]:
                row["contract"]["slots"][1][0]["input_tokens"] -= 1
            with self.assertRaisesRegex(ValueError, "target arrival tokens"):
                draft.draft()
            for row in draft.results[1:]:
                row["contract"]["slots"][1][0]["input_tokens"] += 1
                row["contract"]["output_limits"][0] += 1
            with self.assertRaisesRegex(ValueError, "target arrival tokens"):
                draft.draft()

    def test_invalid_cohort_or_source_rejected_before_launch(self):
        c = self.example
        for fault in ("warm", "width", "length", "control", "old"):
            bundle = deepcopy(c.bundle)
            case, old = bundle["case"], deepcopy(c.options["old"])
            w, row = case["workloads"][1], case["traffic"][1]
            if fault == "warm":
                row["cache_hit_rate"] = 0.35
            elif fault == "width":
                w["batch"] = 4
            elif fault == "length":
                w["input_tokens"] -= 1
            elif fault == "control":
                case["control_study"] = "unexpected"
            else:
                old.update(workloads=case["workloads"], traffic=case["traffic"])
            row["workload_sha256"] = digest(w)
            bundle["case_sha256"] = digest(case)
            with self.subTest(fault=fault), patch.object(cal.host.launch, "Engine") as blocked:
                with self.assertRaisesRegex(ValueError, "screening|target arrival"):
                    c.prepare(bundle=bundle, old=old, expected_cohort_sha256=digest(bundle))
                blocked.assert_not_called()

    def test_arrival_slots_are_never_a_fixed_replica_route(self):
        case = deepcopy(self.example.bundle["case"])
        case.update(target_replicas=True)
        case["model"]["architecture"] = "qwen3_5"
        self.assertFalse(cal.prep.capacity.routed(case, "new_optimized"))
        projected = cal.prep.capacity.fixed_profile(case)
        self.assertTrue(cal.prep.capacity.routed(projected, "new_optimized"))
        self.assertNotIn("batch_timeout_ms", projected)
        self.assertIn("traffic", case)
