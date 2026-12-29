"""Default joint GP selection. Counts and timings are CPU fixtures only."""

import math
import unittest

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
import switch_joint_cases as data


class ProbabilityTests(unittest.TestCase):
    def build(self, chunks, budget):
        f = data.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["baseline"]["prefill_chunk"] = 2048
        f.case.update(
            price={"card_seconds": 50, "setup_s": 0}, rewrite_reserves_sha256=data.digest("pinned")
        )
        f.policy = data.joint.defaults(f.case, f.profile)
        f.policy.update(
            budget=budget, output_mode="natural", references=list(map(data.digest, f.ref))
        )
        items = {}
        for chunk in chunks:
            cfg = dict(f.case["baseline"], prefill_chunk=chunk)
            self.assertTrue(data.switch_space.estimate(f.case, cfg)["feasible"])
            key = data.digest(cfg)
            items[key] = dict(
                candidate=key,
                settings=cfg,
                memory=dict(route="unknown", evidence=[]),
                transfer=None,
                heuristic=-chunk,
                primary_mechanisms=1,
                card_seconds=3,
                rewrite_reserve={"total_ns": 5_000_000_000},
            )
        rows, seen = [], set()
        for chunk in (128, 192):
            request = data.rank.select(f.case, items, f.profile, f.policy, rows)["request"]
            self.assertEqual(request["treatment"]["prefill_chunk"], chunk)
            rec = f.simulate(request, (1.05, 1.07))
            row = data.evidence.verify(f.case, f.policy, request, rec, seen)
            row["screen_usage"] = data.rank.switch_screen_usage.assess(f.case, request, rec, 3)
            rows.append(row)
        self.items = items
        self.f, self.rows = f, rows

    def choose(self):
        f = self.f
        return data.rank.select(f.case, self.items, f.profile, f.policy, self.rows)

    def test_last_draw_scans_every_feasible_marginal(self):
        self.build([*range(128, 1024, 64), 4096], 3)
        decision = self.choose()
        self.assertEqual(decision["method"], "one")
        self.assertEqual(decision["request"]["treatment"]["prefill_chunk"], 4096)
        self.assertEqual(decision["marginal_candidates"], 13)
        self.assertLessEqual(len(decision["ranking"]), 12)
        champion = decision["ranking"][0]
        self.assertEqual(champion["one"], 10 / 128)
        self.assertEqual(champion["two"], champion["one"])
        self.assertEqual(decision["rewrite_validation"]["total_ns"], 5_000_000_000)
        del self.items[data.digest(dict(self.f.case["baseline"], prefill_chunk=960))]
        self.assertEqual(self.choose()["request"]["candidate"], champion["candidate"])

    def test_omitted_marginal_can_improve_a_pair_even_when_it_cannot_win_alone(self):
        self.build([*range(128, 1024, 64), 4096], 4)
        key = data.digest(dict(self.f.case["baseline"], prefill_chunk=4096))
        candidate = self.items.pop(key)
        original = self.choose()
        self.items[key] = candidate
        revised = self.choose()
        prior = original["ranking"][0]["two"]
        self.assertGreater(prior, 10 / 128)
        self.assertGreater(revised["ranking"][0]["two"], prior)
        self.assertIn(key, revised["promoted_marginals"])
        self.assertLessEqual(len(revised["ranking"]), 12)
        self.assertEqual(len({r["candidate"] for r in revised["ranking"]}), 12)

    def test_extra_scan_cannot_bypass_veto_or_missing_validation_budget(self):
        self.build([*range(128, 1024, 64), 4096, 4032, 3968], 3)
        for chunk in (4096, 4032, 3968):
            key = data.digest(dict(self.f.case["baseline"], prefill_chunk=chunk))
            if chunk == 4096:
                self.items[key]["memory"].update(route="avoid", reasons=["failure"])
            elif chunk == 4032:
                self.items[key].pop("rewrite_reserve")
            else:
                self.items[key]["rewrite_reserve"]["total_ns"] = 100 * 10**9
        result = self.choose()
        self.assertTrue(all(x["settings"]["prefill_chunk"] < 1024 for x in result["ranking"]))

    def test_unique_pair_uses_one_common_union_then_the_stronger_first_draw(self):
        self.build([128, 192, 640, 4096], 4)
        decision = self.choose()
        self.assertEqual(decision["method"], "two")
        winner, other = decision["ranking"]
        self.assertEqual(winner["two"], other["two"])
        self.assertGreater(winner["one"], other["one"])
        self.assertEqual(decision["request"]["treatment"]["prefill_chunk"], 4096)
        # Identical observations make the three tasks independent. Fit each
        # scalar GP and integrate a bivariate normal, without acquisition draws.
        y = np.array([r["margins"] for r in self.rows])
        np.testing.assert_array_equal(y[0], y[1])

        def features(rows):
            return np.array(
                [
                    data.rank.encode(
                        self.f.case, self.items[r["candidate"]]["settings"], self.f.profile
                    )
                    for r in rows
                ]
            )

        def kernel(a, b):
            return 0.05 * np.exp(-0.5 * ((a[:, None] - b) ** 2).sum(axis=-1))

        x, q = features(self.rows), features([winner, other])
        cross = kernel(q, x)
        weights = np.linalg.solve(kernel(x, x) + 0.01 * np.eye(2), cross.T).T
        cov = kernel(q, q) + 0.01 * np.eye(2) - weights @ cross.T
        sd = np.sqrt(np.diag(cov))
        za, zb = (weights @ y) / sd[:, None]
        rho = cov[0, 1] / math.prod(sd)

        def both(a, b):
            def integrand(t):
                return (
                    math.exp(-t * t / 2)
                    / math.sqrt(2 * math.pi)
                    * ndtr((b - rho * t) / math.sqrt(1 - rho * rho))
                )

            return quad(integrand, -math.inf, a, epsabs=1e-12)[0]

        pa, pb = math.prod(ndtr(za)), math.prod(ndtr(zb))
        union = pa + pb - math.prod(both(a, b) for a, b in zip(za, zb))
        self.assertGreater(pa, pb)
        self.assertAlmostEqual(union, 0.11627502090012, places=10)
        self.assertAlmostEqual(winner["two"], union, delta=0.001)
