"""Synthetic, disposable ledgers for source precision and target failure carryover."""

from copy import deepcopy
import math
import unittest

import switch_transfer_guard_cases as guards
from switch_holdout_cases import digest, transfer
from switch_transfer_identity_cases import ranking


class CheckpointEvidence(unittest.TestCase):
    def setUp(self):
        self.guard = guards.TransferGuards()
        self.guard.setUp()
        self.addCleanup(self.guard.doCleanups)
        self.data, self.f = self.guard.data, self.guard.f

    def add(self, day, name, payload, **kw):
        return self.data.add(day, name, implementation="same", payload=payload, **kw)

    def plan(self, target, *, cost=0.0, before="2026-11-04", implementation="same", **kw):
        case = self.data.cases[target]
        policy = dict(
            self.f.policy,
            cost=cost,
            case_sha256=digest(case),
            references=[digest([case["model"]["name"], w]) for w in case["workloads"]],
            implementation_sha256=digest(implementation),
            transition_sha256=digest(["review", target]),
            weights_sha256=digest("new"),
            tokenizer_bundle_sha256=digest("same"),
        )
        policy.update(kw)
        profile = dict(
            self.f.profile, features=dict(compute=0.1, communication=0.8, memory=0.05, gap=0.05)
        )
        space = dict(
            candidates=[self.f.cfg],
            estimates=[dict(devices=4, headroom_gib=10)],
            baseline_estimate=dict(devices=4),
        )
        items = ranking.prepare(case, space, profile, policy, root=self.f.root, before=before)
        return items[digest(self.f.cfg)], ranking.select(case, items, profile, policy, [])

    def test_alias_different_index_and_reference_is_one_source(self):
        a = self.add(1, "A", "source")
        alias = self.add(2, "Alias", "source")
        target = self.add(4, "Target", "new")
        solo, _ = self.plan(target, before="2026-11-02")
        paired, _ = self.plan(target)
        for k in ("posterior", "sd", "net_lower"):
            self.assertEqual(paired["transfer"][k], solo["transfer"][k])
        groups = paired["transfer"]["features"]["source_groups"]
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["ids"], [a, alias])
        self.assertEqual(groups[0]["contexts"], 2)
        blocked, decision = self.plan(target, cost=0.26)
        self.assertIsNone(blocked["transfer"])
        # Uncertainty removes a bonus, it does not ban independent screening.
        self.assertEqual(decision["action"], "screen")
        self.assertNotIn("prior_sha256", decision["request"])
        report = self.data.report(cost=0.26)
        self.assertEqual(report["trials"][-1]["abstention"], "uncertain_gain")
        self.assertEqual(report["trials"][-1]["source_groups"], groups)
        self.assertEqual(report["slices"]["equal_model"]["models"], 3)
        self.assertEqual(report["slices"]["equal_checkpoint"]["checkpoints"], 2)

    def test_independent_states_with_identical_indexes_can_still_clear_cost(self):
        self.add(1, "A", "one", weight="index")
        self.add(2, "B", "two", weight="index")
        target = self.add(4, "Target", "new", weight="index")
        item, decision = self.plan(target, cost=0.26)
        self.assertGreater(item["transfer"]["net_lower"], 0)
        self.assertIn("prior_sha256", decision["request"])
        trial = self.data.report(cost=0.26)["trials"][-1]
        self.assertEqual(trial["net_lower"], item["transfer"]["net_lower"])
        self.assertEqual(len(trial["source_groups"]), 2)

    def test_independent_contexts_share_precision_and_preserve_distances(self):
        self.add(1, "A", "shared")
        self.add(2, "B", "shared")
        rows = transfer._history(self.f.root, None)
        for n in (1, 2, 7):
            vectors = [[1.0, i / n] for i in range(n)]
            data = [(rows[i % 2], v, False, "proof") for i, v in enumerate(vectors)]
            observations, detail = transfer._observations(data, 0.1)
            self.assertEqual(len(observations), n)
            self.assertAlmostEqual(math.fsum(x[0] ** 2 for x, _ in observations), 1.0)
            for i, ((x, y), group) in enumerate(zip(observations, detail)):
                self.assertAlmostEqual(x[1] / x[0], vectors[i][1])
                self.assertAlmostEqual(y / x[0], 0.6)
                self.assertEqual(group["vectors_for_state"], n)
                self.assertAlmostEqual(group["effective_noise"], math.sqrt(n) * 0.1)

    def test_dispersion_across_aliases_and_veto_are_not_averaged_away(self):
        self.add(1, "A", "shared")
        self.add(2, "Alias", "shared", ms=150)
        target = self.add(4, "Target", "new")
        trial = self.data.report()["trials"][-1]
        self.assertGreater(trial["source_groups"][0]["between_sd"], 0.3)
        self.assertIsNone(self.plan(target)[0]["transfer"])
        failed = self.add(3, "B", "shared", bad=True)
        last = self.data.report()["trials"][-1]
        self.assertEqual(last["blocked_by"], [failed])
        self.assertFalse(last["attempts"]["calibrated"])

    def test_renewed_transition_preserves_failure_only_for_the_same_implementation(self):
        self.add(1, "A", "source")
        failed = self.add(2, "Target", "new", bad=True)
        target = self.add(4, "Target", "new")
        early, request = self.plan(target, before="2026-11-02")
        self.assertIsNotNone(early["transfer"])
        self.assertEqual(request["action"], "screen")
        actual, stop = self.plan(target)
        self.assertEqual(stop["action"], "no_candidate")
        self.assertEqual(actual["memory"]["route"], "avoid")
        self.assertEqual([r["id"] for r in actual["memory"]["evidence"]], [failed])
        self.assertIsNone(actual["transfer"])
        trial = self.data.report()["trials"][-1]
        self.assertEqual(trial["target_vetoes"], [failed])
        self.assertEqual(trial["abstention"], "negative_veto")
        for changed in (
            dict(implementation="updated"),
            dict(weights_sha256=digest("updated")),
            dict(tokenizer_bundle_sha256=digest("different tokenizer")),
            dict(references=[digest("different answers")]),
        ):
            with self.subTest(field=next(iter(changed))):
                other, reopened = self.plan(target, **changed)
                self.assertNotEqual(other["memory"]["route"], "avoid")
                self.assertEqual(reopened["action"], "screen")

    def test_same_day_is_excluded_and_success_is_not_relabelled_exact(self):
        first = self.add(1, "A", "source")
        self.add(2, "Target", "new")
        self.add(3, "Target", "new", bad=True, review=4)
        target = self.add(4, "Target", "new")
        item, _ = self.plan(target)
        self.assertEqual(item["memory"]["evidence"], [])
        self.assertEqual(item["transfer"]["ids"], [first])
        row = self.data.report()["trials"][-1]
        self.assertTrue(row["attempts"]["calibrated"])
        self.assertFalse(row["target_vetoes"])

    def test_paid_slices_use_the_frozen_prefix_and_mark_split_days(self):
        a = self.add(1, "A", "source")
        b = self.add(2, "B", "x")
        c = self.add(2, "C", "y", bad=True)
        bundle = self.data.account(a, b, c)
        entry = bundle["entries"][-1]
        for event in entry["reservation"]["events"]:
            event["ns"] += 10**10
        bundle["reviews"][c]["sha256"] = digest(entry)
        limited = self.data.report(accounting=bundle, budget_card_ns=40 * 10**9)
        prefix = limited["budget"]
        self.assertEqual(prefix["split_day"], "2026-11-02")
        self.assertNotIn("C", prefix["slices"]["by"]["model"])
        self.assertEqual(
            prefix["slices"]["equal_checkpoint"]["attempted_checkpoints"]["calibrated"], 1
        )
        self.assertEqual(
            limited["slices"]["equal_checkpoint"]["negative_transfer_rate"]["calibrated"], 0.5
        )
        full = self.data.report(accounting=deepcopy(bundle), budget_card_ns=60 * 10**9)["budget"]
        self.assertIsNone(full["split_day"])
        bad = full["slices"]["by"]["model"]["C"]
        self.assertEqual(bad["strategies"]["calibrated"]["negative_transfer_card_ns"], 20 * 10**9)
        self.assertEqual(bad["common"]["count"], 0)
        self.assertNotIn("events", str(full["slices"]))
