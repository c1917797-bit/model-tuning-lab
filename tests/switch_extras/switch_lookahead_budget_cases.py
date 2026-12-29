"""Synthetic, deterministic decisions. No claim about observed speed or pass rate."""

import unittest

import switch_budget_cases as fixtures


class LookaheadBudget(unittest.TestCase):
    def setUp(self):
        self.f = fixtures.BudgetCases()
        self.f.setUp()
        self.f.case["price"]["card_seconds"] = 2000

    def prediction(self, budget, scales):
        self.f.policy["budget"] = budget
        for row, scale in zip(self.f.rows, scales):
            row.update(margins=[1 - scale, 1 - scale, 1 / scale - 1])
        return self.f.select()

    def test_rounding_does_not_override_joint_gp_maximum(self):
        # With the old draw order the original cases below rounded
        # 0.1171875 and 0.125 together, and 0.2755126953125 and
        # 0.28253173828125 together. Retain the former shortlist cases and
        # demonstrate actual reversals after the full marginal scan: 0.1171875
        # vs 0.125 (one), and 0.28688265 vs 0.29407646 (adaptive two).
        for budget, original, previous, conflict, method in (
            (3, (1.15, 1.04), (1.22, 1.02), (1.22, 1.04), "one"),
            (4, (1.01, 1.08), (1.23, 1.12), (1.22, 1.01), "two"),
        ):
            with self.subTest(method=method):
                for scales in (original, previous, conflict):
                    result = self.prediction(budget, scales)
                    self.assertEqual(result["method"], method)
                    self.assertGreater(result["marginal_candidates"], 12)
                    scores = [row[method] for row in result["ranking"]]
                    self.assertEqual(scores, sorted(scores, reverse=True))
                rows = result["ranking"]
                rounded = max(
                    rows,
                    key=lambda r: (
                        round(r[method], 2),
                        r["heuristic"],
                        -r["primary_mechanisms"],
                        r["candidate"],
                    ),
                )
                self.assertEqual(round(rounded[method], 2), round(rows[0][method], 2))
                self.assertGreater(rounded["heuristic"], rows[0]["heuristic"])
                self.assertLess(rounded[method], rows[0][method])

    def mixed(self):
        self.f.profile = fixtures.switch_profile.analyze(
            fixtures.ROOT / "examples/switch_profile/compute", expected_ranks=4
        )
        self.f.seed_history(same_device_count=False)

    def test_exact_probability_tie_uses_lower_charge(self):
        self.mixed()
        step = self.prediction(3, (4, 4))
        self.assertEqual({row["one"] for row in step["ranking"]}, {0})
        self.assertEqual(step["ranking"][0]["card_seconds"], 258.432)
        # A finite set of draws without a pass is not proof of infeasibility.
        self.assertEqual(step["action"], "screen")

    def cold(self):
        self.mixed()
        self.f.rows.clear()
        self.f.case["price"]["card_seconds"] = 516.864
        self.f.policy.update(objective=fixtures.EFFICIENCY)
        return self.f

    def test_uninformed_seed_preserves_an_affordable_next_attempt(self):
        f = self.cold()
        first = f.select()
        self.assertEqual(first["method"], "profile_seed")
        self.assertEqual(first["seed_constraint"], "preserve_affordable_successor")
        self.assertNotIn("one", first["ranking"][0])
        self.assertEqual(first["ranking"][0]["card_seconds"], 258.432)
        key = first["request"]["candidate"]
        row = dict(
            candidate=key,
            hard_failures=[],
            screening_pass=False,
            margins=[-0.1] * 3,
            evidence=fixtures.digest(key),
            content_sha256=fixtures.digest("local fixture"),
        )
        f.rows.append(row)
        second = f.select()
        self.assertEqual(second["action"], "screen")
        self.assertNotEqual(second["request"]["candidate"], key)
        self.assertEqual(
            second["estimated_card_seconds_left"], second["ranking"][0]["card_seconds"]
        )
        row["screening_pass"] = True
        self.assertEqual(f.select()["action"], "screening_pass")
        row["hard_failures"] = ["answer_mismatch"]
        self.assertEqual(f.select()["action"], "quality_review")

    def test_seed_reservation_is_scoped_to_card_efficiency_and_verified_prefix(self):
        f = self.cold()
        f.policy["objective"] = "pass_probability"
        self.assertEqual(f.select()["ranking"][0]["card_seconds"], 344.576)
        f.policy["objective"] = fixtures.EFFICIENCY
        f.case["price"]["card_seconds"] = 344.576 + 516.864
        seed = f.select()
        self.assertNotIn("seed_constraint", seed)
        self.assertEqual(seed["ranking"][0]["card_seconds"], 344.576)
        f.rows.append(
            dict(
                candidate=seed["request"]["candidate"],
                margins=[-0.1] * 3,
                hard_failures=[],
                evidence=fixtures.digest("local seed"),
                content_sha256=fixtures.digest("receipt"),
            )
        )
        result = f.select()
        self.assertEqual(result["seed_constraint"], "preserve_affordable_successor")
        self.assertEqual(result["ranking"][0]["card_seconds"], 258.432)

    def test_no_forced_pair_when_unfunded_held_or_backed_by_a_positive_prior(self):
        f = self.cold()
        f.policy["budget"] = 1
        best = f.select()["ranking"][0]
        self.assertEqual(best["card_seconds"], 344.576)
        f.policy["budget"] = 4
        f.case["price"]["card_seconds"] -= 0.001
        self.assertEqual(f.select()["request"]["candidate"], best["candidate"])
        f.case["price"]["card_seconds"] = 516.864
        best["memory"].update(route="probe", net_lower=0.1)
        self.assertEqual(f.select()["request"]["candidate"], best["candidate"])
        best["memory"].update(route="review")
        cheap = [v for v in f.items.values() if v["card_seconds"] == 258.432]
        for v in cheap[1:]:
            v["memory"].update(route="avoid", reasons=["rejected"])
        self.assertEqual(f.select()["request"]["candidate"], best["candidate"])
