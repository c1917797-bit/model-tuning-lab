"""Synthetic, independently reviewed test ledgers for prefill-mode isolation."""

from copy import deepcopy
import sys
import unittest
from unittest.mock import patch

import switch_holdout_cases as fixture
from switch_holdout_cases import digest, jc, transfer


class ChunkTransfer(unittest.TestCase):
    def setUp(self):
        # Mixed receipt verification loads the paired-noise checker lazily.
        modules = patch.object(sys, "path", [str(fixture.ROOT / "scripts"), *sys.path])
        modules.start()
        self.addCleanup(modules.stop)
        self.data = fixture.JointHoldout()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.f = self.data.f

    def case(self, name, mode):
        case = deepcopy(self.f.case)
        case["workloads"] = case["workloads"][:1]
        case["model"].update(
            name=name, config_sha256=digest([name]), weight_index_sha256=digest(name)
        )
        if mode is not None:
            case["chunked_prefill"] = mode
        return case

    def protocol(self, mode):
        return jc.contract(self.case("Target", mode), self.f.policy, self.f.profile, self.f.cfg)

    def source(self, mode, *, mixed=False):
        return self.data.add(1, "Source", prepared=self.case("Source", mode), mixed=mixed)

    def target(self, mode, *, mixed=False):
        key = self.data.add(4, "Target", prepared=self.case("Target", mode), mixed=mixed)
        case = self.data.cases[key]
        policy = dict(
            self.f.policy,
            case_sha256=digest(case),
            references=[digest(["Target", case["workloads"][0]])],
        )
        live = transfer.priors(
            self.f.root, case, policy, self.f.profile, [self.f.cfg], before="2026-11-04"
        )
        report = self.data.report(cost=policy["cost"], cases=list(self.data.cases.values()))
        return live.get(digest(self.f.cfg)), report["trials"][-1]

    def test_explicit_and_default_on_agree_but_off_changes_the_signature(self):
        default, on, off = map(self.protocol, (None, True, False))
        self.assertIs(default.get("chunked_prefill"), True)
        self.assertIs(off.get("chunked_prefill"), False)
        self.assertEqual(default, on)
        model = self.case("Target", None)["model"]
        self.assertNotEqual(
            jc.target_for(model, on)["workload"], jc.target_for(model, off)["workload"]
        )

    def test_legacy_digest_preserved_and_non_boolean_declarations_rejected(self):
        model = self.case("Target", None)["model"]
        p = self.protocol(None)
        p.pop("chunked_prefill", None)
        # Original fixed-batch v1 field order, independent of the current writer.
        fields = (
            "name hardware control workloads weight_index_sha256 config_sha256 "
            "output_mode references runtime_sha256 scope"
        ).split()
        prior = [p[k] for k in fields] + [p["limits"][k] for k in jc.LIMITS]
        prior.extend([p["dominant"], p["traffic"]])
        self.assertEqual(jc.target_for(model, p)["workload"], "joint-service-" + digest(prior))
        for mode in (None, 0, 1, "false"):
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                jc.target_for(model, dict(p, chunked_prefill=mode))

    def test_fixed_whole_prompts_transfer_between_known_peers(self):
        source = self.source(False)
        live, row = self.target(False)
        self.assertEqual(live["ids"], [source])
        self.assertEqual(row["train_ids"], [source])
        self.assertEqual(row["net_lower"], live["net_lower"])

    def test_mixed_default_transfers_to_explicit_on(self):
        source = self.source(None, mixed=True)
        live, row = self.target(True, mixed=True)
        self.assertEqual(live["ids"], [source])
        self.assertEqual(row["train_ids"], [source])
        self.assertEqual(row["net_lower"], live["net_lower"])

    def mismatch(self, old, new, *, mixed):
        source = self.source(old, mixed=mixed)
        live, row = self.target(new, mixed=mixed)
        self.assertEqual(row["source_audit"][source], "chunked_prefill_mismatch")
        self.assertIsNone(live)
        self.assertEqual(row["train_ids"], [])
        self.assertIsNone(row["predictions"]["nearest"])
        self.assertIsNone(row["predictions"]["calibrated"])

    def test_fixed_chunked_to_whole_prompt_isolation(self):
        self.mismatch(True, False, mixed=False)

    def test_mixed_whole_prompt_to_chunked_isolation(self):
        self.mismatch(False, True, mixed=True)

    def legacy(self, *, bad=False):
        original = jc.contract

        def old_protocol(*args, **kwargs):
            p = original(*args, **kwargs)
            p.pop("chunked_prefill", None)
            return p

        # Only the historical writer is old. Read, review and replay normally.
        with patch.object(jc, "contract", old_protocol):
            return self.data.add(2, "Legacy", bad=bad)

    def test_legacy_mode_cannot_supply_a_positive_prior(self):
        source = self.legacy()
        live, row = self.target(True)
        self.assertIn(source, row["source_audit"])
        self.assertEqual(row["train_ids"], [])
        self.assertIsNone(row["predictions"]["nearest"])
        self.assertIsNone(live)

    def test_legacy_failure_still_vetoes_an_otherwise_usable_prior(self):
        self.source(False)
        bad = self.legacy(bad=True)
        live, row = self.target(False)
        self.assertIsNone(live)
        self.assertIn(bad, row["blocked_by"])
        self.assertEqual(row["abstention"], "negative_veto")

    def rejected_target(self, *, mode=False, changed_control=False):
        self.source(False)
        case = self.case("Target", mode)
        if changed_control:
            case["baseline"]["prefill_chunk"] = 512
        with patch.object(self.f, "cfg", dict(self.f.cfg, prefill_chunk=4096)):
            return self.data.add(2, "Target", prepared=case, bad=True)

    def test_idle_treatment_chunk_cannot_erase_same_target_failure(self):
        bad = self.rejected_target()
        live, row = self.target(False)
        self.assertIn(bad, row["target_vetoes"])
        self.assertEqual(row["abstention"], "negative_veto")
        self.assertIsNone(live)

    def test_idle_chunk_failure_survives_both_placeholder_changes_without_transfer(self):
        bad = self.rejected_target(changed_control=True)
        self.f.policy["allow_transfer"] = False
        case = self.case("Target", False)
        policy = dict(
            self.f.policy,
            case_sha256=digest(case),
            references=[digest(["Target", case["workloads"][0]])],
        )
        vetoes = {}
        self.assertFalse(
            transfer.priors(
                self.f.root,
                case,
                policy,
                self.f.profile,
                [self.f.cfg],
                before="2026-11-04",
                _target_vetoes=vetoes,
            )
        )
        self.assertEqual([r["id"] for r in vetoes.get(digest(self.f.cfg), [])], [bad])

    def test_enabled_chunk_failure_is_not_an_idle_alias(self):
        bad = self.rejected_target(mode=True)
        live, row = self.target(False)
        self.assertNotIn(bad, row["blocked_by"])
        self.assertTrue(live)
