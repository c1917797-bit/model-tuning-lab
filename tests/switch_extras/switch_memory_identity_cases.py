"""Disposable ledgers exercise the identity shared by ranking, replay and holdout."""

import json
import unittest
from unittest.mock import patch

import switch_holdout_cases as fixture
import switch_joint_cases as joint
from switch_holdout_cases import digest, memory


class ObservationIdentity(unittest.TestCase):
    def setUp(self):
        self.data = fixture.JointHoldout()
        self.data.setUp()
        self.addCleanup(self.data.doCleanups)
        self.f = self.data.f

    def rewrite(self, key, old, new):
        # Simulate separately reviewed imports. Local write_new already rejects
        # duplicate artifact IDs in one directory at publication time.
        path = self.f.dest / (key + ".yaml")
        text = path.read_text(encoding="utf-8")
        self.assertIn(old, text)
        path.write_text(text.replace(old, new), encoding="utf-8")
        ledger = json.loads(self.f.ledger.read_text())
        ledger[key]["sha256"] = memory.lessons.digest(path)
        self.f.ledger.write_text(json.dumps(ledger))

    def target(self):
        return memory.inventory(self.f.root)[0]["samples"][0]["target"]

    def check_reimport(self, mixed):
        a = self.data.add(1, "A", ms=138, mixed=mixed, content="original")
        b = self.data.add(2, "A", ms=138, mixed=mixed, content="other")
        query = self.target()
        self.rewrite(b, digest("other"), digest("original"))
        first = memory.recommend(query, root=self.f.root, before="2026-11-02")
        self.assertEqual(first["route"], "review")
        self.assertLess(first["net_lower"], 0)
        with self.assertRaisesRegex(ValueError, "duplicate measurement"):
            memory.recommend_many([query], root=self.f.root)
        with self.assertRaisesRegex(ValueError, "duplicate measurement"):
            memory.recommend(query, root=self.f.root, probes=[b])
        retained = memory.recommend(query, root=self.f.root, exclude=[b])
        self.assertIsNone(retained["prior"])
        self.assertEqual(memory.holdout(self.f.root)["eligible"], 0)
        with self.assertRaisesRegex(ValueError, "overlapping evidence"):
            memory.compare(a, b, root=self.f.root)
        with self.assertRaisesRegex(ValueError, "duplicate evidence"):
            self.data.report()

    def test_fixed_batch_reimport_cannot_promote_a_gain(self):
        self.check_reimport(False)

    def test_mixed_traffic_reimport_cannot_promote_a_gain(self):
        self.check_reimport(True)

    def test_distinct_observations_with_equal_metrics_remain_independent(self):
        self.data.add(1, "A", ms=138)
        self.data.add(2, "A", ms=138)
        result = memory.recommend(self.target(), root=self.f.root)
        self.assertEqual(result["route"], "probe")
        self.assertGreater(result["net_lower"], 0)
        self.assertEqual(len(result["evidence"]), 2)
        self.assertEqual(memory.holdout(self.f.root)["eligible"], 1)

    def test_unbound_content_is_not_an_exact_prior(self):
        key = self.data.add(1, "A", content="one")
        target = self.target()
        self.rewrite(key, "content_sha256: " + digest("one"), "content_sha256: " + digest("other"))
        with self.assertRaisesRegex(ValueError, "unbound"):
            memory.recommend(target, root=self.f.root)

    def test_zero_execution_id_is_not_an_exact_prior(self):
        key = self.data.add(1, "A")
        query = self.target()
        self.rewrite(key, digest(key), "0" * 64)
        self.rewrite(key, "evidence: " + "0" * 64, "evidence: '" + "0" * 64 + "'")
        with self.assertRaises(ValueError):
            memory.recommend(query, root=self.f.root)

    def test_legacy_fixed_batch_remains_bound_to_execution(self):
        self.f.insert()
        result = memory.recommend(self.target(), root=self.f.root)
        self.assertEqual(result["route"], "probe")
        self.assertEqual(len(memory._identities(result["evidence"][0])), 1)

    def test_joint_display_name_cannot_cancel_exact_veto_or_create_transfer(self):
        self.data.add(1, "A")
        bad = self.data.add(2, "A", bad=True)
        query = self.target()
        for alias in ("A", "a", "Alias"):
            renamed = dict(query, model=alias)
            result = memory.recommend(renamed, root=self.f.root)
            self.assertEqual(result["route"], "avoid")
            self.assertIn(bad, [r["id"] for r in result["evidence"]])
        # An alternative model label alone cannot contribute cross-model evidence.
        early = memory.recommend(dict(query, model="Alias"), root=self.f.root, before="2026-11-02")
        self.assertIsNone(early["prior"])
        new_case = dict(query, workload="joint-service-" + digest("other contract"))
        self.assertEqual(memory.recommend(new_case, root=self.f.root)["route"], "review")

    def test_last_probe_freezes_training_but_not_visible_exact_loss(self):
        key = self.data.add(1, "A")
        self.data.add(2, "A", ms=159, review=3)
        kwargs = dict(root=self.f.root, probes=[key], cost=0.05)
        earlier = memory.recommend(self.target(), before="2026-11-03", **kwargs)
        later = memory.recommend(self.target(), before="2026-11-04", **kwargs)
        self.assertEqual(earlier["route"], "probe")
        self.assertEqual(later["route"], "avoid")
        self.assertEqual(earlier["posterior"], later["posterior"])

    def test_exact_failure_beats_cross_model_hint_in_chronological_replay(self):
        self.data.add(1, "A")
        failed = self.data.add(2, "B", bad=True)
        self.data.add(3, "B")
        trial = self.data.report()["trials"][-1]
        self.assertEqual(trial["blocked_by"], [failed])
        self.assertEqual(trial["abstention"], "negative_veto")
        self.assertFalse(trial["attempts"]["calibrated"])

    def test_later_alias_cannot_change_an_earlier_generic_cross_model_fold(self):
        # A later B import reused an old A measurement. That import must be
        # excluded from its own fold, without changing B's older prediction.
        self.data.add(1, "A")
        self.data.add(2, "B")
        self.data.add(3, "B")
        rows = memory.inventory(self.f.root)
        for r in rows:
            sample = r["samples"][0]
            sample["target"].update(workload="offline-batch", strategy="test")
        rows[2]["samples"][0]["canonical_sha256"] = rows[0]["samples"][0]["canonical_sha256"]

        def replay(prefix):
            with patch.object(memory, "inventory", return_value=prefix):
                return memory.holdout(self.f.root, cross_model_only=True)["trials"]

        early = replay(rows[:2])
        self.assertEqual(early[-1]["train_ids"], [rows[0]["id"]])
        late = replay(rows)
        self.assertEqual(early, late[:2])
        self.assertEqual(late[-1]["train_ids"], [])

    def test_new_execution_id_cannot_reuse_a_prior_content_for_calibration(self):
        rank = joint.rank
        old, content = digest("old"), digest("same observation")
        receipt = dict(evidence=digest("new"), content_sha256=content, candidate="x")
        for exact in (True, False):
            candidate = dict(
                memory=dict(
                    evidence=[dict(evidence=old, canonical_sha256=content)] if exact else []
                ),
                transfer=None
                if exact
                else dict(
                    evidence=[old], canonical_evidence=[content], posterior=0.2, sd=0.1, ids=["old"]
                ),
            )
            step = dict(action="screen", method="one", request={})
            with (
                self.subTest(exact=exact),
                patch.object(rank, "prepare", return_value={"x": candidate}),
                patch.object(rank, "select", return_value=step),
                patch.object(rank.evidence, "verify", return_value=receipt),
                patch.object(rank, "calibrate", side_effect=AssertionError("reused first trial")),
                self.assertRaisesRegex(ValueError, "already included in prior"),
            ):
                rank.plan({}, {}, {}, dict(budget=1, noise=0.1, cost=0), [{}])
