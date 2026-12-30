"""Disposable ledgers and synthetic clocks, never service or savings evidence."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import yaml

import switch_transfer_history_cost_cases as paid

SCRIPTS = str(Path(__file__).resolve().parents[2] / "scripts")
with patch.object(sys, "path", [SCRIPTS, *sys.path]):
    import switch_target_update as update

digest = paid.fixture.digest
SECOND = 10**9


class TransferComparison(unittest.TestCase):
    def setUp(self):
        paths = patch.object(sys, "path", [SCRIPTS, *sys.path])
        paths.start()
        self.addCleanup(paths.stop)
        self.fx = paid.HistoryCost()
        self.fx.setUp()
        self.addCleanup(self.fx.doCleanups)

    def source(self, day, name, *, kind="stable", state=None):
        # Last valid on 11/06. Available to earlier forecasts but not itself a
        # target in the 11/13 report. Restore the exact rate pins in the fixture.
        key = self.fx.add(day, name, source=True, payload=state or name)
        f = self.fx.data.f
        path = f.dest / (key + ".yaml")
        record = yaml.safe_load(path.read_text(encoding="utf-8"))
        row, protocol = record["results"], record["protocol"]
        row.update(scope="service", request_sha256=protocol["request_sha256"])
        if kind != "missing":
            # Same medians, different paired uncertainty.
            row["paired_rates"] = [
                dict(control=[10, 100, 1000], treatment=[8, 160, 200])
                if kind == "noisy"
                else dict(control=[100] * 3, treatment=[160] * 3)
            ]
            protocol["paired_rates_sha256"] = update.rates_pin(row)
            sd = update.replay_noise(row)["paired_sd"]
            prior = dict(route="review", posterior=None, evidence=[])
            row["calibration"] = update.update(row, prior, max(0.1, sd), 0.0)
            self.assertEqual(
                row["calibration"]["route"], "review" if kind == "noisy" else "review_candidate"
            )
        path.write_text(yaml.safe_dump(record, sort_keys=False), encoding="utf-8")
        ledger = json.loads(f.ledger.read_text())
        ledger[key]["sha256"] = paid.fixture.memory.lessons.digest(path)
        f.ledger.write_text(json.dumps(ledger))
        return key

    def expensive_source(self):
        noisy = self.source(1, "U", kind="noisy")
        steady = self.source(2, "S")
        target = self.fx.add(4, "T", bad=True, payload="target")
        account = self.fx.data.account(noisy, steady, target)
        for entry, seconds in zip(account["entries"], (50, 10, 20)):
            events = entry["reservation"]["events"]
            events[2]["ns"] = events[1]["ns"] + seconds * SECOND // events[1]["cards"]
            events[3]["ns"] = events[2]["ns"] + SECOND
            account["reviews"][entry["experiment_id"]]["sha256"] = digest(entry)
        return noisy, steady, target, account

    def test_isolated_source_still_paid_and_unmatched_target_keeps_its_cost(self):
        noisy, steady, target, account = self.expensive_source()
        report = self.fx.replay(account, 80 * SECOND)
        budget = report["budget"]
        self.assertEqual(budget["spent_card_ns"], 80 * SECOND)
        self.assertEqual(budget["history_card_ns"], {noisy: 50 * SECOND, steady: 10 * SECOND})
        self.assertEqual(budget["history_first_used_by"], {noisy: target, steady: target})
        (trial,) = report["trials"]
        self.assertEqual(trial["candidate_ids"], [noisy, steady])
        self.assertEqual(trial["held_sources"], {noisy: "source_review"})
        self.assertEqual(trial["train_ids"], [steady])
        self.assertEqual(trial["source_groups"][0]["ids"], [steady])
        self.assertIsNone(trial["gain"])
        for scope in (report, budget):
            comparison = scope["review_comparison"]
            self.assertEqual(comparison["grouped"], scope["strategies"]["calibrated"])
            self.assertEqual(comparison["pooled"]["attempts"], 0)
            self.assertEqual(comparison["shared"]["attempts"], 0)
            self.assertEqual(comparison["neither"], 0)
            added = comparison["added"]
            self.assertEqual(added["attempts"], 1)
            self.assertEqual(added["negative_transfers"], 1)
            self.assertIsNone(added["mae"])
        self.assertEqual(added["attempt_card_ns"], 20 * SECOND)
        self.assertEqual(added["negative_transfer_card_ns"], 20 * SECOND)
        self.assertEqual(added["unmatched_card_ns"], 20 * SECOND)
        self.assertEqual(added["negative_transfer_cost_share"], 1.0)
        self.assertEqual(added["paired_targets"], {})
        self.assertEqual(added["attempted_targets"][target]["outcome"], "unmatched")
        self.assertIsNone(comparison["pooled"]["negative_transfer_cost_share"])

    def test_dropping_noisy_source_cannot_extend_the_paid_prefix(self):
        noisy, _, target, account = self.expensive_source()
        for limit in (30 * SECOND, 80 * SECOND - 1):
            budget = self.fx.replay(account, limit)["budget"]
            self.assertEqual(budget["stop"], "insufficient_budget")
            self.assertEqual(budget["shortfall_card_ns"], 80 * SECOND - limit)
            self.assertEqual(budget["first_excluded"], target)
            self.assertEqual(budget["charged_card_ns"], {})
            self.assertEqual(budget["spent_card_ns"], 0)
            self.assertEqual(budget["review_comparison"]["added"]["attempts"], 0)
        account["reviews"][noisy]["state"] = "pending"
        budget = self.fx.replay(account, 80 * SECOND)["budget"]
        self.assertEqual(budget["stop"], "unpaid_history")
        self.assertEqual(budget["unpaid_history_ids"], [noisy])
        self.assertEqual(budget["spent_card_ns"], 0)

    def test_shared_then_new_scored_attempts_at_their_original_dates(self):
        steady = self.source(1, "S")
        first = self.fx.add(2, "B", payload="B")
        noisy = self.source(3, "U", kind="noisy")
        next_id = self.fx.add(4, "C", payload="C")
        account = self.fx.data.account(steady, first, noisy, next_id)
        report = self.fx.replay(account, 4 * paid.LEASE)
        earlier, later = report["trials"]
        self.assertEqual(earlier["train_ids"], [steady])
        self.assertEqual(earlier["held_sources"], {})
        self.assertEqual(later["candidate_ids"], [steady, first, noisy])
        self.assertEqual(later["train_ids"], [steady, first])
        self.assertEqual(later["held_sources"], {noisy: "source_review"})
        budget = report["budget"]
        self.assertEqual(budget["history_first_used_by"], {steady: first, noisy: next_id})
        self.assertEqual(budget["target_spent_card_ns"], 2 * paid.LEASE)
        self.assertEqual(budget["common"]["count"], 2)
        comparison = budget["review_comparison"]
        for name, ids in (
            ("shared", {first}),
            ("pooled", {first}),
            ("added", {next_id}),
            ("grouped", {first, next_id}),
        ):
            stats = comparison[name]
            self.assertEqual(set(stats["paired_targets"]), ids)
            self.assertEqual(stats["scored"], len(ids))
            self.assertEqual(stats["attempt_card_ns"], len(ids) * paid.LEASE)
            self.assertEqual(stats["negative_transfer_card_ns"], 0)
        self.assertEqual(comparison["added"]["mae"], later["errors"]["calibrated"])

    def test_all_aliases_of_unverified_checkpoint_stay_out_of_fit(self):
        missing = self.source(1, "U", kind="missing")
        alias = self.source(2, "Alias", state="U")
        steady = self.source(3, "S")
        target = self.fx.add(4, "T", payload="T")
        account = self.fx.data.account(missing, alias, steady, target)
        report = self.fx.replay(account, 4 * paid.LEASE)
        (trial,) = report["trials"]
        self.assertEqual(trial["candidate_ids"], [missing, alias, steady])
        self.assertEqual(
            trial["held_sources"], {missing: "unverified_dispersion", alias: "shared_checkpoint"}
        )
        self.assertEqual(trial["train_ids"], [steady])
        self.assertEqual(report["review_comparison"]["added"]["attempts"], 1)
        self.assertEqual(report["budget"]["spent_card_ns"], 4 * paid.LEASE)

    def test_hard_veto_still_stops_every_group(self):
        noisy = self.source(1, "U", kind="noisy")
        steady = self.source(2, "S")
        bad = self.fx.add(3, "Other", bad=True, source=True, payload="other")
        target = self.fx.add(4, "T", payload="target")
        account = self.fx.data.account(noisy, steady, bad, target)
        report = self.fx.replay(account, 4 * paid.LEASE)
        (trial,) = report["trials"]
        self.assertEqual(trial["blocked_by"], [bad])
        self.assertEqual(trial["abstention"], "negative_veto")
        self.assertEqual(trial["train_ids"], [])
        self.assertEqual(report["budget"]["spent_card_ns"], 4 * paid.LEASE)
        comparison = report["budget"]["review_comparison"]
        self.assertEqual(comparison["neither"], 1)
        self.assertEqual(comparison["grouped"]["attempts"], 0)
        self.assertIsNone(comparison["grouped"]["negative_transfer_cost_share"])
