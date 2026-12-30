"""State isolation with service-shaped synthetic receipts in disposable review ledgers."""

from copy import deepcopy
import unittest

import switch_replay_noise_cases as replay

joint, digest, transfer = replay.joint, replay.digest, replay.transfer


class TransferIsolation(unittest.TestCase):
    def fixture(self, name, weight=None):
        f = joint.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.case["model"].update(
            name=name,
            config_sha256=digest(["config", name]),
            weight_index_sha256=digest(["state", weight or name]),
        )
        f.policy.update(
            scope="service",
            runtime_sha256=digest("private contract"),
            attestation_sha256=digest("review"),
            allow_transfer=True,
            case_sha256=digest(f.case),
        )
        f.profile["synthetic"] = False
        return f

    def setUp(self):
        self.target = self.fixture("C")
        self.request = self.target.plan()["decision"]["request"]
        self.key = self.request["candidate"]
        self.records = {}
        self.receipts = {}

    def add(self, name, kind="steady", *, weight=None):
        # Each independent source was measured without consulting the test ledger.
        f = self.fixture(name, weight)
        if weight is not None:
            for batch in f.ref:
                for row in batch:
                    row["prompt_sha256"] = digest([name, row["prompt_sha256"]])
            f.policy["references"] = list(map(digest, f.ref))
        noisy = kind in ("source_review", "rejected")
        rec = replay.source.example(
            f, (noisy, noisy), treatment=replay.source.TREATMENT if noisy else (80,) * 3
        )
        for cell in rec["cells"]:
            for pair in cell["pairs"]:
                for arm in pair:
                    sid = arm["sample_id"] = digest([name, arm["sample_id"]])
                    arm["rank_proofs"] = {k: digest([sid, k]) for k in arm["rank_proofs"]}
        if kind == "unmatched":
            rec["cells"][0]["pairs"][0][0]["requests"][0]["answer_sha256"] = digest("wrong")
        result = f.plan([rec])
        request, row = result["requests"][0], result["observations"][0]
        self.assertEqual(self.key, request["candidate"])
        item = joint.evidence.proposal(f.case, f.policy, f.profile, request, row)
        if kind == "unverified_dispersion":
            item["results"].pop("paired_rates")
            item["protocol"].pop("paired_rates_sha256")
            item["results"].pop("pooled")
            item["protocol"].pop("pooled_sha256")
        if kind == "source_review":
            self.assertEqual(row["calibration"]["route"], "review")
            self.assertGreater(row["gain"], 0)
        if kind == "unmatched":
            self.assertTrue(row["hard_failures"])
        item["decision"] = "rejected" if kind in ("rejected", "unmatched") else "accepted"
        key = replay.ReplayNoise().adopt(self.target, item, name.lower())
        self.records[key] = item
        self.receipts[key] = rec
        return key

    def priors(self, **kw):
        f = self.target
        return transfer.priors(
            f.root, f.case, dict(f.policy, **kw), f.profile, [self.request["treatment"]]
        )

    def assert_independent(self, original, kept, held):
        result = self.priors()
        self.assertIn(self.key, result)
        fit = result[self.key]
        self.assertEqual(fit["ids"], [kept])
        for key in ("posterior", "sd", "net_lower", "evidence", "canonical_evidence"):
            self.assertEqual(fit[key], original[key])
        self.assertEqual(
            [x for group in fit["features"]["source_groups"] for x in group["ids"]], [kept]
        )
        self.assertEqual(len(fit["held_sources"]), len(held))
        self.assertEqual({source["id"] for source in fit["held_sources"]}, set(held))
        for source in fit["held_sources"]:
            key = source["id"]
            self.assertEqual(source["reason"], held[key])
            row = self.records[key]["results"]
            self.assertEqual(source["evidence"], row["evidence"])
            self.assertEqual(source["canonical_sha256"], row["content_sha256"])
            self.assertEqual(
                source["sha256"], joint.file_digest(self.target.dest / (key + ".yaml"))
            )
        return fit

    def test_only_calibrated_source_informs_the_target_observation(self):
        a = self.add("A")
        baseline = self.priors()[self.key]
        b = self.add("B", "source_review")
        fit = self.assert_independent(baseline, a, {b: "source_review"})
        f = self.target
        req = f.plan()["decision"]["request"]
        self.assertEqual(req["prior_sha256"], digest(fit))
        receipt = f.simulate(req)
        update = f.plan([receipt])["observations"][0]["calibration"]
        self.assertEqual(update["sources"], [a])
        self.assertEqual(update["prior_evidence"], fit["evidence"])
        self.assertEqual(update["prior"], baseline["posterior"])

    def test_missing_repeats_do_not_erase_an_independent_checkpoint(self):
        a = self.add("A")
        baseline = self.priors()[self.key]
        b = self.add("B", "unverified_dispersion")
        self.assert_independent(baseline, a, {b: "unverified_dispersion"})

    def test_alias_with_fresh_references_to_the_held_checkpoint_cannot_revive_it(self):
        a = self.add("A")
        baseline = self.priors()[self.key]
        b = self.add("B", "source_review")
        alias = self.add("Alias", weight="B")
        self.assert_independent(baseline, a, {b: "source_review", alias: "shared_checkpoint"})

    def test_real_vetoes_take_precedence_over_isolation(self):
        self.add("A")
        self.assertIn(self.key, self.priors(cost=0.6))
        self.add("B", "source_review")
        self.assertEqual(self.priors(cost=0.6), {})
        self.add("Rejected", "rejected")
        self.assertEqual(self.priors(), {})

    def test_unmatched_output_blocks_otherwise_independent_support(self):
        self.add("A")
        self.add("Unmatched", "unmatched")
        self.assertEqual(self.priors(), {})

    def assert_reuse_rejected(self, b):
        f = self.target
        req = f.plan()["decision"]["request"]
        self.assertEqual(req["candidate"], self.key)
        # Rebinding the old execution to a new request changes its content
        # digest while leaving the complete sample and rank proof set intact.
        repeated = deepcopy(self.receipts[b])
        repeated["request_sha256"] = digest(req)
        with self.assertRaisesRegex(ValueError, "already included in prior"):
            f.plan([repeated])
        for field in ("evidence", "content_sha256"):
            fresh = f.simulate(req)
            fresh["cells"][0]["pairs"][0][0]["sample_id"] = self.records[b]["results"][field]
            with (
                self.subTest(field=field),
                self.assertRaisesRegex(ValueError, "already included in prior"),
            ):
                f.plan([fresh])

    def test_held_evidence_is_reserved_before_calibration(self):
        self.add("A")
        self.assert_reuse_rejected(self.add("B", "source_review"))

    def test_veto_does_not_make_either_historical_execution_available_again(self):
        a = self.add("A")
        b = self.add("B", "rejected")
        self.assertEqual(self.priors(), {})
        self.assert_reuse_rejected(a)
        self.assert_reuse_rejected(b)

    def test_no_bonus_does_not_make_fitted_observations_available_again(self):
        a = self.add("A")
        self.target.policy["noise"] = 1.0
        self.assertEqual(self.priors(), {})
        self.assert_reuse_rejected(a)

    def assert_review_only(self, held, remaining):
        f = self.target
        self.assertEqual(self.priors(), {})
        item = joint.rank.prepare(f.case, f.space, f.profile, f.policy, root=f.root)[self.key]
        self.assertIsNone(item["transfer"])
        review = item["transfer_review"]
        self.assertEqual([x["id"] for x in review["held_sources"]], [held])
        self.assertEqual([x["id"] for x in review["remaining"]], remaining)
        req = f.plan()["decision"]["request"]
        self.assertEqual(req["transfer_review_sha256"], digest(review))
        self.assertNotIn("prior_sha256", req)
        update = f.plan([f.simulate(req)])["observations"][0]["calibration"]
        self.assertEqual(update["sources"], [])
        for key in [held, *remaining]:
            self.assert_reuse_rejected(key)

    def test_held_evidence_is_reserved_even_when_no_source_can_train(self):
        self.assert_review_only(self.add("B", "source_review"), [])

    def test_remaining_evidence_is_also_reserved_if_the_fit_abstains(self):
        a = self.add("A")
        b = self.add("B", "unverified_dispersion")
        self.assertEqual(self.priors()[self.key]["ids"], [a])
        self.target.policy["noise"] = 0.7
        self.assert_review_only(b, [a])


if __name__ == "__main__":
    unittest.main()
