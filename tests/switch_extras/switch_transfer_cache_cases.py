"""Cold and warm source isolation in disposable service ledgers."""

import json
import sys
import unittest
from unittest.mock import patch

import yaml

from switch_holdout_cases import ROOT, digest, evidence, memory, transfer
import switch_transfer_guard_cases as guards


class TransferCache(unittest.TestCase):
    def setUp(self):
        modules = patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path])
        modules.start()
        self.addCleanup(modules.stop)
        self.guard = guards.TransferGuards()
        self.guard.setUp()
        self.addCleanup(self.guard.doCleanups)
        self.data = self.guard.data
        self.f = self.guard.f
        self.f.cfg["prefix_cache"] = 1
        self.f.policy["cache_rate_tolerance"] = 1

    def mixed(self, day, name, rate, *, control=None, treatment=None, **options):
        key = self.data.add(day, name, mixed=True, **options)
        case = self.data.cases[key]
        case["traffic"][0]["cache_hit_rate"] = rate
        load = case["workloads"][0]
        tokens = load["input_tokens"]
        path = self.f.dest / (key + ".yaml")
        old = yaml.safe_load(path.read_text(encoding="utf-8"))
        row = old["results"]
        for arm, hits in (("control", control), ("treatment", treatment)):
            if hits is None:
                target = rate if old["protocol"][arm]["prefix_cache"] else 0
                hits = [round(target * tokens)] * 3
            for record, n in zip(row["cells"][0]["trace"][arm], hits):
                record.update(cached_tokens=n, cache_hit_rate=n / tokens)
        policy = dict(self.f.policy, references=[digest([name, load])], case_sha256=digest(case))
        request = dict(
            candidate=digest(self.f.cfg),
            treatment=self.f.cfg,
            case_sha256=digest(case),
            policy_sha256=digest(policy),
        )
        entry = dict(old, **evidence.proposal(case, policy, self.f.profile, request, row))
        entry["decision"] = old["decision"]
        path.write_text(yaml.safe_dump(entry, sort_keys=False), encoding="utf-8")
        ledger = json.loads(self.f.ledger.read_text())
        ledger[key]["sha256"] = memory.lessons.digest(path)
        self.f.ledger.write_text(json.dumps(ledger))
        return key

    def predictions(self, key):
        case = self.data.cases[key]
        live = self.guard.live(case)
        trial = self.data.report(cases=[case])["trials"][-1]
        self.assertEqual(bool(live), trial["attempts"]["calibrated"])
        return live.get(digest(self.f.cfg)), trial

    def test_fixed_cache_without_hits_cannot_supply_a_gain(self):
        old = self.data.add(1, "A")
        live, trial = self.predictions(self.data.add(4, "Target"))
        self.assertIsNone(live)
        self.assertEqual(trial["source_audit"][old], "cache_state_unverified")
        self.assertIsNone(trial["nearest_id"])

    def test_fixed_control_cache_cannot_import_a_veto_or_erase_exact_failure(self):
        self.f.case["baseline"]["prefix_cache"] = 1
        self.f.cfg["prefix_cache"] = 0
        peer = self.data.add(1, "Peer", ms=200)
        failed = self.data.add(2, "Target", bad=True)
        _, trial = self.predictions(self.data.add(4, "Target"))
        self.assertEqual(trial["source_audit"][peer], "cache_state_unverified")
        self.assertEqual(trial["blocked_by"], [failed])
        self.assertEqual(trial["abstention"], "negative_veto")

    def test_cold_trace_ignores_hot_gain_and_hot_failure_even_with_wide_tolerance(self):
        hot = self.mixed(1, "Hot", 0, treatment=[4096] * 3)
        failed = self.mixed(2, "Other", 0, treatment=[0, 0, 4096], ms=200)
        cold = self.mixed(3, "Cold", 0)
        live, trial = self.predictions(self.mixed(4, "Target", 0))
        self.assertEqual(trial["blocked_by"], [])
        self.assertEqual(trial["source_audit"][hot], "cache_state_mismatch")
        self.assertEqual(trial["source_audit"][failed], "cache_state_mismatch")
        self.assertEqual(trial["candidate_ids"], [cold])
        self.assertEqual(live["ids"], [cold])

    def test_warm_control_checked_per_round_without_requiring_identical_hit_counts(self):
        self.f.case["baseline"]["prefix_cache"] = 1
        self.f.cfg["prefix_cache"] = 0
        miss = self.mixed(1, "Miss", 0.5, control=[2048, 0, 2048])
        hit = self.mixed(2, "Hit", 0.5, control=[2047, 2048, 2049])
        live, trial = self.predictions(self.mixed(4, "Target", 0.5))
        self.assertEqual(trial["source_audit"][miss], "cache_state_mismatch")
        self.assertEqual(trial["nearest_id"], hit)
        self.assertEqual(live["ids"], [hit])

    def test_matching_warm_veto_remains_operative_and_traffic_pin_stays_strict(self):
        cold = self.mixed(1, "Cold", 0)
        failed = self.mixed(2, "Peer", 0.5, ms=200)
        live, trial = self.predictions(self.mixed(4, "Target", 0.5))
        self.assertEqual(trial["source_audit"][cold], "traffic_mismatch")
        self.assertEqual(trial["blocked_by"], [failed])
        self.assertIsNone(live)

    def test_revalidated_target_failure_precedes_peer_even_after_tolerance_change(self):
        failed = self.mixed(1, "Target", 0.5, treatment=[2047, 2048, 2049], bad=True)
        old_peer = self.mixed(2, "Old", 0.5)
        self.f.policy["cache_rate_tolerance"] = 0.01
        fresh = self.mixed(3, "Peer", 0.5)
        target = self.mixed(4, "Target", 0.5)
        live, trial = self.predictions(target)
        self.assertIsNone(live)
        self.assertEqual(trial["target_vetoes"], [failed])
        self.assertEqual(trial["source_audit"][old_peer], "traffic_mismatch")
        self.assertEqual(trial["candidate_ids"], [fresh])
        self.assertEqual(trial["abstention"], "negative_veto")
        case = self.data.cases[target]
        policy = dict(
            self.f.policy,
            references=[digest(["Target", case["workloads"][0]])],
            case_sha256=digest(case),
            allow_transfer=False,
        )
        vetoes = {}
        transfer.priors(
            self.f.root,
            case,
            policy,
            self.f.profile,
            [self.f.cfg],
            before="2026-11-04",
            _target_vetoes=vetoes,
        )
        self.assertEqual([x["id"] for x in vetoes[digest(self.f.cfg)]], [failed])

    def test_target_failure_must_still_match_every_round_and_the_trace(self):
        self.mixed(1, "Target", 0.5, treatment=[2048, 2048, 2049], bad=True)
        self.mixed(2, "Target", 0.25, bad=True)
        self.f.policy["cache_rate_tolerance"] = 0
        fresh = self.mixed(3, "Peer", 0.5)
        live, trial = self.predictions(self.mixed(4, "Target", 0.5))
        self.assertEqual(trial["target_vetoes"], [])
        self.assertEqual(live["ids"], [fresh])
