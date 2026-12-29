"""Disposable review ledgers only. No measured or adopted repository data is modified."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import switch_holdout_cases as fixture
from switch_holdout_cases import digest, memory, transfer


class TransferGuards(unittest.TestCase):
    def setUp(self):
        self.data = fixture.JointHoldout()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.f = self.data.f

    def live(self, case, *, before="2026-11-04", cost=0, reviews=None, **extra):
        policy = dict(
            self.f.policy,
            case_sha256=digest(case),
            cost=cost,
            references=[digest([case["model"]["name"], w]) for w in case["workloads"]],
            **extra,
        )
        if reviews is not None:
            policy["runtime_reviews"] = reviews
        return transfer.priors(
            self.f.root, case, policy, self.f.profile, [self.f.cfg], before=before
        )

    def rewrite(self, key, old, new):
        path = self.f.dest / (key + ".yaml")
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")
        ledger = json.loads(self.f.ledger.read_text())
        ledger[key]["sha256"] = memory.lessons.digest(path)
        self.f.ledger.write_text(json.dumps(ledger))

    def test_imported_stream_cannot_turn_an_abstention_into_a_prior(self):
        self.data.add(1, "A", content="one")
        b = self.data.add(2, "B", content="two")
        c = self.data.add(4, "C")
        case = self.data.cases[c]
        self.rewrite(b, digest("two"), digest("one"))
        self.assertEqual(self.live(case, before="2026-11-02", cost=0.26), {})
        for check in (lambda: self.live(case, cost=0.26), self.data.report):
            with self.assertRaisesRegex(ValueError, "duplicate evidence"):
                check()

    def test_live_and_holdout_reject_unbound_fixed_batch_content(self):
        a = self.data.add(1, "A", content="one")
        c = self.data.add(4, "C")
        self.rewrite(a, "content_sha256: " + digest("one"), "content_sha256: " + digest("other"))
        for check in (lambda: self.live(self.data.cases[c]), self.data.report):
            with self.assertRaisesRegex(ValueError, "unbound"):
                check()

    def test_backtest_uses_one_inventory_for_all_targets(self):
        for day in (1, 2, 3):
            self.data.add(day, "M" + str(day))
        with patch.object(memory, "inventory", wraps=memory.inventory) as loader:
            result = self.data.report()
            self.assertEqual(result["common"]["count"], 2)
            self.assertEqual(loader.call_count, 1)

    def test_candidate_duplicates_cannot_amplify_a_forecast(self):
        self.data.add(1, "A")
        case = self.data.cases[self.data.add(4, "C")]
        policy = dict(self.f.policy, case_sha256=digest(case), references=[digest("one")])
        with self.assertRaisesRegex(ValueError, "duplicate transfer candidate"):
            transfer.priors(
                self.f.root,
                case,
                policy,
                self.f.profile,
                [self.f.cfg, deepcopy(self.f.cfg)],
                before="2026-11-04",
            )

    def test_extreme_noise_cannot_promote_a_nonfinite_or_singular_fit(self):
        self.data.add(1, "A")
        case = self.data.cases[self.data.add(4, "C")]
        for noise in (1e-300, 1e-13, 1e200):
            with self.subTest(noise=noise):
                self.f.policy["noise"] = noise
                self.assertEqual(self.live(case), {})
                trial = self.data.report(noise=noise)["trials"][-1]
                self.assertIsNone(trial["predictions"]["calibrated"])
                self.assertFalse(trial["attempts"]["calibrated"])
                json.dumps(trial, allow_nan=False)

    def pair(self):
        a = self.data.add(1, "A", implementation="runtime", payload="a")
        self.f.policy["runtime_sha256"] = digest("new")
        c = self.data.add(4, "C", implementation="runtime", payload="c")
        self.target = self.data.cases[c]
        self.identity = dict(
            transition_sha256=digest(["review", c]),
            implementation_sha256=digest("runtime"),
            weights_sha256=digest("c"),
            tokenizer_bundle_sha256=digest("same"),
        )
        bundle = {}
        for key, runtime, payload in ((a, "r", "a"), (c, "new", "c")):
            m = self.data.cases[key]["model"]
            entry = dict(
                runtime_sha256=digest(runtime),
                config_sha256=m["config_sha256"],
                weights_sha256=digest(payload),
                tokenizer_bundle_sha256=digest("same"),
                author="operator",
                stack={
                    k: digest(k)
                    for k in (
                        "image",
                        "libraries",
                        "framework_source",
                        "device_binding",
                        "service_settings",
                        "cache_policy",
                    )
                },
            )
            bundle[digest(runtime)] = dict(
                entry=entry,
                review=dict(
                    state="adopted",
                    reviewer="auditor",
                    reviewed_on="2026-11-03",
                    review_by="2027-01-01",
                    sha256=digest(entry),
                ),
            )
        return bundle

    def test_unreviewed_runtime_change_cannot_grant_a_bonus(self):
        self.pair()
        self.assertEqual(self.live(self.target, **self.identity), {})
        trial = self.data.report()["trials"][-1]
        self.assertFalse(trial["attempts"]["calibrated"])
        self.assertIsNone(trial["predictions"]["nearest"])
        self.assertEqual(trial["abstention"], "runtime_review_required")

    def test_reviewed_equivalent_stack_is_identical_in_forecast_and_ranking(self):
        bundle = self.pair()
        fit = self.live(self.target, reviews=bundle, **self.identity)[digest(self.f.cfg)]
        trial = self.data.report(runtime_reviews=bundle)["trials"][-1]
        self.assertEqual(fit["posterior"], trial["predictions"]["calibrated"])
        self.assertEqual(fit["net_lower"], trial["net_lower"])
        self.assertNotIn("auditor", json.dumps(trial))
        for kind in (
            "missing",
            "same_day",
            "expired",
            "pending",
            "self",
            "changed",
            "identity",
            "partial",
            "different_stack",
            "stack_hash_only",
        ):
            altered = deepcopy(bundle)
            row = altered[digest("new")]
            entry, review = row["entry"], row["review"]
            if kind == "missing":
                del altered[digest("r")]
            if kind == "same_day":
                review["reviewed_on"] = "2026-11-04"
            if kind == "expired":
                review["review_by"] = "2026-11-03"
            if kind == "pending":
                review["state"] = "pending"
            if kind == "self":
                review["reviewer"] = entry["author"]
            if kind == "identity":
                entry["weights_sha256"] = digest("wrong")
            if kind == "partial":
                entry["stack"].pop("libraries")
            if kind == "different_stack":
                entry["stack"]["image"] = digest("elsewhere")
            if kind == "stack_hash_only":
                entry["stack"] = digest(entry["stack"])
            review["sha256"] = digest("drift") if kind == "changed" else digest(entry)
            with self.subTest(kind=kind):
                self.assertEqual(self.live(self.target, reviews=altered, **self.identity), {})
                trial = self.data.report(runtime_reviews=altered)["trials"][-1]
                self.assertFalse(trial["attempts"]["calibrated"])

    def test_unreviewed_different_runtime_does_not_erase_a_failure(self):
        self.data.add(1, "A")
        self.f.policy["runtime_sha256"] = digest("different")
        bad = self.data.add(2, "B", bad=True)
        self.f.policy["runtime_sha256"] = digest("r")
        c = self.data.add(4, "C")
        self.assertEqual(self.live(self.data.cases[c]), {})
        trial = self.data.report()["trials"][-1]
        self.assertEqual(trial["blocked_by"], [bad])
        self.assertEqual(trial["abstention"], "negative_veto")
