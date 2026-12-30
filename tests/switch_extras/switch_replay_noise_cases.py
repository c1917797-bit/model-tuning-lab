"""Synthetic local ledger replay of verified fixed pairs and arrival walls."""

from copy import deepcopy
from datetime import date
import json
import unittest

import switch_target_noise_cases as source
import switch_joint_transfer as transfer

joint, digest = source.joint, source.digest
memory = joint.switch_memory


class ReplayNoise(unittest.TestCase):
    def make(self, *, noisy=True, mixed=False, rejected=False, cost=0.0):
        f = joint.Decisions()
        f.setUp()
        self.addCleanup(f.doCleanups)
        f.policy.update(
            scope="service",
            runtime_sha256=digest("private contract"),
            attestation_sha256=digest("review"),
            allow_transfer=True,
            cost=cost,
        )
        f.profile["synthetic"] = False
        rec = source.example(f, (noisy, noisy), mixed=mixed)
        if rejected:
            batch = rec["cells"][0]["pairs"][0][0]
            batch["requests"][0]["answer_sha256"] = digest("wrong output")
        result = f.plan([rec])
        request, row = result["requests"][0], result["observations"][0]
        record = joint.evidence.proposal(f.case, f.policy, f.profile, request, row)
        self.assertEqual(record["decision"], "rejected" if rejected else "inconclusive")
        if not rejected:
            # Exercise the external adoption boundary only in an isolated test directory.
            record["decision"] = "accepted"
        return f, request, record

    def adopt(self, f, record, suffix="paired"):
        key = "exp-" + date.today().strftime("%Y%m%d") + "-" + suffix
        joint.write_new(record, key, f.dest)
        ledger = json.loads(f.ledger.read_text())
        ledger[key] = dict(
            state="adopted",
            review_by="2099-12-01",
            skills=["skill"],
            reason="local test",
            sha256=joint.file_digest(f.dest / (key + ".yaml")),
        )
        f.ledger.write_text(json.dumps(ledger))
        return key

    def peer(self, f, request):
        case = deepcopy(f.case)
        case["model"].update(
            name="Peer", config_sha256=digest("other config"), weight_index_sha256=digest("peer")
        )
        return transfer.priors(
            f.root,
            case,
            dict(f.policy, case_sha256=digest(case)),
            f.profile,
            [request["treatment"]],
        )

    def test_self_reported_certainty_cannot_override_replayed_repeats(self):
        for mixed in (False, True):
            with self.subTest(mixed=mixed):
                f, request, record = self.make(mixed=mixed)
                fit = record["results"]["calibration"]
                fit.update(route="review_candidate", sd=0.001, net_lower=1)
                fit["target_noise"].update(paired_sd=0, effective=0.001)
                self.adopt(f, record)
                advice = memory.recommend(record["environment"], root=f.root)
                self.assertEqual(advice["route"], "review")
                self.assertAlmostEqual(advice["effective_noise"], source.paired_oracle())
                self.assertEqual(self.peer(f, request), {})
                history = transfer._history(f.root, None)
                _, details = transfer._observations([(history[0], [1], False, "ok")], 0.1)
                self.assertAlmostEqual(details[0]["paired_sd"], source.paired_oracle())
                self.assertAlmostEqual(details[0]["effective_noise"], source.paired_oracle())

    def test_prior_calibration_veto_survives_a_more_favorable_policy(self):
        f, request, record = self.make(noisy=False, cost=0.5)
        self.assertEqual(record["results"]["calibration"]["route"], "review")
        self.adopt(f, record)
        f.policy["cost"] = 0.0
        advice = memory.recommend(record["environment"], root=f.root)
        self.assertEqual(advice["route"], "review")
        self.assertIsNone(advice["posterior"])
        self.assertIn("source calibration requires review", advice["reasons"])
        self.assertEqual(self.peer(f, request), {})

    def test_one_uncertain_record_among_six_steady_trials_is_not_a_hard_veto(self):
        f, req, first = self.make()
        # Generate the independent trials against the same frozen empty history.
        steady = []
        for i in range(6):
            receipt = source.example(f, (False, False))
            for cell in receipt["cells"]:
                for pair in cell["pairs"]:
                    for arm in pair:
                        sid = arm["sample_id"] = digest([i, arm["sample_id"]])
                        arm["rank_proofs"] = {str(k): digest([sid, k]) for k in range(4)}
            row = f.plan([receipt])["observations"][0]
            self.assertEqual(row["calibration"]["route"], "review_candidate")
            item = joint.evidence.proposal(f.case, f.policy, f.profile, req, row)
            item["decision"] = "accepted"
            steady.append(item)
        target = first["environment"]
        for i, record in enumerate(steady):
            self.adopt(f, record, f"steady{i}")
        self.assertEqual(memory.recommend(target, root=f.root)["route"], "probe")
        self.assertTrue(self.peer(f, req))
        self.adopt(f, first)
        mixed = memory.recommend(target, root=f.root)
        self.assertEqual(len(mixed["evidence"]), 7)
        self.assertEqual(mixed["route"], "review")
        self.assertIn("source calibration requires review", mixed["reasons"])
        self.assertEqual(self.peer(f, req), {})

    def test_equal_medians_do_not_erase_noise_after_independent_adoption(self):
        for mixed in (False, True):
            for noisy in (True, False):
                with self.subTest(mixed=mixed, noisy=noisy):
                    f, request, record = self.make(mixed=mixed, noisy=noisy)
                    original = record["results"]["calibration"]
                    self.assertTrue(record["results"]["screening_pass"])
                    self.assertAlmostEqual(record["results"]["gain"], 0.6)
                    key = self.adopt(f, record)
                    target = record["environment"]
                    advice = memory.recommend_many([target], root=f.root)[0]
                    self.assertAlmostEqual(advice["net_lower"], original["net_lower"])
                    self.assertAlmostEqual(advice["sd"], original["sd"])
                    self.assertEqual(advice["route"], "review" if noisy else "probe")
                    probe = memory.recommend(target, root=f.root, probes=[key])
                    self.assertAlmostEqual(probe["net_lower"], original["net_lower"])
                    self.assertEqual(bool(self.peer(f, request)), not noisy)
                    self.assertNotIn("paired_rates", json.dumps(advice))

    def test_unreplayed_old_noise_cannot_supply_a_new_positive_prior(self):
        f, request, record = self.make()
        record["results"].pop("paired_rates", None)
        record["protocol"].pop("paired_rates_sha256", None)
        record["results"].pop("pooled")
        record["protocol"].pop("pooled_sha256")
        # A pre-pooling archive only had the median margins.
        data = record["results"]
        data.update(joint.evidence.jc.summarize(data["cells"], record["protocol"]["limits"]))
        self.adopt(f, record)
        advice = memory.recommend(record["environment"], root=f.root)
        self.assertEqual(advice["route"], "review")
        self.assertIsNone(advice["net_lower"])
        self.assertEqual(self.peer(f, request), {})

    def test_pooled_gain_and_pins_are_rederived_from_verified_repeats(self):
        for mixed in (False, True):
            f, _, record = self.make(mixed=mixed)
            for change in ("gain", "cells", "pin"):
                edited = deepcopy(record)
                panel = edited["results"]["pooled"]
                if change == "gain":
                    panel["gain"] = 10
                if change == "cells":
                    panel["cells"][0]["ratios"].reverse()
                edited["protocol"]["pooled_sha256"] = (
                    digest("old") if change == "pin" else digest(panel)
                )
                with self.assertRaisesRegex(ValueError, "pooled"):
                    memory._samples(edited)

    def test_old_rejection_and_exact_cost_veto_are_not_downgraded(self):
        for rejected, cost in ((True, 0), (False, 0.6)):
            with self.subTest(rejected=rejected, cost=cost):
                f, request, record = self.make(noisy=False, rejected=rejected, cost=cost)
                self.adopt(f, record)
                self.assertEqual(
                    memory.recommend(record["environment"], root=f.root, cost=cost)["route"],
                    "avoid",
                )
                self.assertEqual(self.peer(f, request), {})
                self.assertIn(request["candidate"], f.plan()["decision"]["held"])

    def test_stale_pair_order_and_missing_or_wrong_arms_are_rejected(self):
        f, req, record = self.make()
        rates = record["results"]["paired_rates"]
        self.assertEqual(len(rates), len(f.case["workloads"]))
        self.assertEqual(len(rates[0]["treatment"]), f.policy["repeats"])
        for mutate in (
            lambda r: r["paired_rates"][0]["control"].reverse(),
            lambda r: r["paired_rates"][0]["treatment"].pop(),
            lambda r: r["paired_rates"][0].pop("control"),
            lambda r: r["paired_rates"][0]["control"].__setitem__(1, True),
            lambda r: r["paired_rates"][0]["control"].__setitem__(1, 123),
            lambda r: r.pop("paired_rates"),
        ):
            edited = deepcopy(record)
            mutate(edited["results"])
            with self.subTest(mutate=mutate), self.assertRaises(ValueError):
                memory._samples(edited)
        row = dict(record["results"])
        row.pop("paired_rates")
        with self.assertRaises(ValueError):
            joint.evidence.proposal(f.case, f.policy, f.profile, req, row)


if __name__ == "__main__":
    unittest.main()
