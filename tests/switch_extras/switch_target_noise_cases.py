"""Deterministic protocol counterexamples, not hardware timings or service evidence."""

from itertools import product
import math
from statistics import median, pstdev
import unittest

import switch_joint_cases as joint
import switch_joint_transfer_cases as transfer

digest = joint.digest
CONTROL = (1600, 160, 16)
# For uncertainty-only tests keep both medians and total work favorable.
# The original reversal is tested separately below.
TREATMENT = (1500, 100, 80)


def paired_oracle():
    # Enumerate ordered draws independently of the compressed implementation.
    return pstdev(
        median(1 / TREATMENT[i] for i in draw) / median(1 / CONTROL[i] for i in draw) - 1
        for draw in product(range(3), repeat=3)
    )


def example(f, volatile=(True, True), *, mixed=False, control=CONTROL, treatment=TREATMENT):
    if mixed:
        f.case["traffic"] = [
            dict(
                workload_sha256=digest(w),
                concurrency=w["batch"],
                arrivals_ms=[0] * w["batch"],
                cache_hit_rate=0,
            )
            for w in f.case["workloads"]
        ]
        f.policy.update(case_sha256=digest(f.case))
    rec = f.simulate(f.plan()["decision"]["request"])
    cells = rec["cells"]
    for cell, varies in zip(cells, volatile):
        for j, pair in enumerate(cell["pairs"][1:]):
            for arm in pair:
                ends = control if arm["arm"] == "control" else treatment
                d = ends[j if varies else 1]
                for request in arm["requests"]:
                    request.update(first_ms=d / 3, last_ms=2 * d / 3, end_ms=d)
    if mixed:
        primary = cells[0]
        for j, pair in enumerate(primary["pairs"]):
            for k, arm in enumerate(pair):
                requests = [cell["pairs"][j][k]["requests"] for cell in cells]
                for batch in requests:
                    for request in batch:
                        request.update(arrival_ms=0, dispatch_ms=0, cached_tokens=0)
                arm["requests"] = requests
        primary.update(reference=f.ref, workload_sha256=digest(f.case["workloads"]))
        rec.update(protocol="joint-arrivals/v1", cells=[primary])
    return rec


class TargetNoise(unittest.TestCase):
    def fixture(self, cls=joint.Decisions):
        f = cls()
        self.addCleanup(f.doCleanups)
        f.setUp()
        return f

    def test_original_noisy_fixture_loses_on_total_work(self):
        for mixed in (False, True):
            f = self.fixture()
            rec = example(f, mixed=mixed, treatment=(2000, 100, 80))
            row = f.plan([rec])["observations"][0]
            self.assertAlmostEqual(row["gain"], 0.6)
            self.assertAlmostEqual(row["pooled"]["gain"], 1776 / 2180 - 1)
            self.assertAlmostEqual(row["margins"][2], 1776 / 2180 - f.policy["throughput_ratio"])
            self.assertFalse(row["screening_pass"])
            self.assertFalse(row["relative_pass"])
            self.assertFalse(row["hard_failures"])
            self.assertAlmostEqual(
                row["calibration"]["target_noise"]["paired_sd"], 0.5905520423109555
            )
            if mixed:
                self.assertEqual(row["pooled"]["wall"]["losses"], [0, 2])

    def test_equal_medians_different_target_uncertainty(self):
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                f = self.fixture()
                steady = example(f, (False, False), mixed=mixed)
                noisy = example(f, mixed=mixed)
                a, b = [f.plan([rec])["observations"][0] for rec in (steady, noisy)]
                self.assertEqual(a["gain"], b["gain"])
                self.assertAlmostEqual(b["gain"], 0.6)
                self.assertTrue(a["screening_pass"] and b["screening_pass"])
                first, second = a["calibration"], b["calibration"]
                self.assertEqual(first["route"], "review_candidate")
                self.assertEqual(second["route"], "review")
                self.assertLess(second["net_lower"], 0)
                self.assertEqual(first["target_noise"]["effective"], f.policy["noise"])
                noise = second["target_noise"]
                self.assertEqual(noise["repeats"], 3)
                self.assertAlmostEqual(noise["effective"], paired_oracle())
                self.assertEqual(noise["nominal_net_lower"], first["net_lower"])
                self.assertGreater(second["sd"], first["sd"])
                self.assertFalse(b["deployment_permitted"])

    def test_fixed_weights_vs_shared_clock_and_warmup(self):
        f = self.fixture()
        rec = example(f, (True, False))
        fixed = f.plan([rec])["observations"][0]["calibration"]["target_noise"]
        self.assertAlmostEqual(fixed["paired_sd"], 0.6 * paired_oracle())
        self.assertEqual(fixed["workload_sd"][1], 0)
        # A volatile class that never determines the wall must not inflate it.
        rec = example(f, (True, False), mixed=True)
        for pair in rec["cells"][0]["pairs"]:
            for arm in pair:
                for r in arm["requests"][1]:
                    r.update(first_ms=1000, last_ms=2000, end_ms=4000)
        rec["cells"][0]["pairs"][0][0]["requests"][0][0]["end_ms"] = 900000
        rec.update(paired_sd=99, noise=100)
        mixed = f.plan([rec])["observations"][0]["calibration"]["target_noise"]
        self.assertEqual(mixed["method"], "paired_wall")
        self.assertEqual(mixed["paired_sd"], 0)
        self.assertEqual(mixed["effective"], f.policy["noise"])

    def test_favorable_prior_cannot_revive_nominal_failure_or_local_loss(self):
        f = self.fixture()
        rec = example(f)
        row = f.plan([rec])["observations"][0]
        prior = dict(route="probe", posterior=2, sd=0.4, evidence=[dict(id="prior")])
        fit = joint.rank.calibrate(row, prior, 0.1, 0.55, receipt=rec)
        self.assertLess(fit["target_noise"]["nominal_net_lower"], 0)
        self.assertGreater(fit["net_lower"], 0)
        self.assertEqual(fit["route"], "review")
        local = joint.rank.calibrate(row, dict(prior, sd=0.01), 0.1, row["gain"], receipt=rec)
        self.assertGreater(local["net_lower"], 0)
        self.assertEqual(local["route"], "review")
        held = joint.rank.calibrate(row, dict(prior, route="avoid"), 0.1, 0, receipt=rec)
        self.assertEqual(held["route"], "avoid")
        self.assertNotIn("posterior", held)
        with self.assertRaisesRegex(ValueError, "different target receipt"):
            joint.rank.calibrate(row, prior, 0.1, 0, receipt=example(f, (False, False)))

    def test_strong_prior_still_requires_strict_target_gain_at_both_rounding_edges(self):
        prior = dict(route="probe", posterior=2, sd=0.01, evidence=[dict(id="prior")])
        for mixed, threshold in product((False, True), (0.4, 0.6)):
            with self.subTest(mixed=mixed, threshold=threshold):
                f = self.fixture()
                # Integer rates for both class summaries and the mixed wall.
                rec = example(
                    f, mixed=mixed, control=(200,) * 3, treatment=(200 / (1 + threshold),) * 3
                )
                row = f.plan([rec])["observations"][0]
                original = digest(row)
                for cost, expected in (
                    (math.nextafter(threshold, 0.0), "review_candidate"),
                    (threshold, "review"),
                    (math.nextafter(threshold, 1.0), "review"),
                ):
                    fit = joint.rank.calibrate(row, prior, 0.1, cost, receipt=rec)
                    self.assertGreater(fit["net_lower"], 0)
                    self.assertEqual(fit["route"], expected)
                self.assertEqual(digest(row), original)

    def test_cross_model_update_once_failure_and_duplicate_sample(self):
        f = self.fixture()
        t = self.fixture(transfer.TransferTests)
        f.profile["synthetic"] = False
        f.policy.update(
            scope="service",
            runtime_sha256=digest("local service contract runtime"),
            attestation_sha256=digest("unit"),
            allow_transfer=True,
        )
        t.policy, t.profile, t.case = f.policy, f.profile, f.case
        f.root = t.root
        t.cfg = f.plan()["decision"]["request"]["treatment"]
        key = t.insert()
        hint = f.plan()["decision"]["ranking"][0]["transfer"]
        rec = example(f)
        row = f.plan([rec])["observations"][0]
        fit = row["calibration"]
        self.assertEqual(fit["prior_kind"], "cross_model")
        self.assertEqual(fit["sources"], [key])
        v, n = hint["sd"] ** 2, paired_oracle() ** 2
        self.assertAlmostEqual(
            fit["posterior"], (n * hint["posterior"] + v * row["gain"]) / (v + n)
        )
        self.assertAlmostEqual(fit["sd"] ** 2, v * n / (v + n))
        self.assertEqual(fit, f.plan([rec])["observations"][0]["calibration"])
        pairs = rec["cells"][0]["pairs"]
        pairs[0][0]["requests"][0]["answer_sha256"] = digest("wrong")
        failed = f.plan([rec])["observations"][0]["calibration"]
        self.assertEqual(failed["route"], "avoid")
        self.assertNotIn("posterior", failed)
        pairs[2][0]["sample_id"] = pairs[1][1]["sample_id"]
        with self.assertRaisesRegex(ValueError, "stale activation or sample"):
            f.plan([rec])


if __name__ == "__main__":
    unittest.main()
