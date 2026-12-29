"""All generated observations stay in private temporary roots, never in the ledger."""

from datetime import date
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_memory as mem
    from switch_record import write_new
finally:
    sys.path.pop(0)


class Clock(date):
    @classmethod
    def today(cls):
        return cls(2026, 12, 30)


class MemoryTests(unittest.TestCase):
    def setUp(self):
        clock = patch.object(mem, "date", Clock)
        clock.start()
        self.addCleanup(clock.stop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.dest = self.root / ".agents/experiments"
        self.dest.mkdir(parents=True)
        (self.dest.parent / "skills.registry.yaml").write_text(
            "skills: [{id: skill, status: stable}]", encoding="utf-8"
        )
        self.ledger = self.root / mem.lesson_review.LEDGER
        self.ledger.write_text("{}", encoding="utf-8")
        self.query = dict(
            model="target",
            architecture="hybrid-64",
            soc="910B4",
            tp=4,
            dtype="BF16",
            framework="runtime-v1",
            workload="service",
            strategy="prefill_chunk",
            knob=64,
            batch=4,
            input_tokens=4096,
            output_tokens=128,
        )

    def insert(
        self,
        day,
        gain,
        *,
        target=None,
        approved=True,
        decision="accepted",
        reviewed_on=None,
        matched=True,
        name="unit",
    ):
        key = f"exp-202611{day:02d}-{name}"
        evidence = hashlib.sha256(key.encode()).hexdigest()
        record = dict(
            schema="model-tuning-experiment/v1",
            status="completed",
            decision=decision,
            artifacts=["sha256:" + evidence],
        )
        item = mem.attach(
            record, target or self.query, gain=gain, matched=matched, evidence=evidence
        )
        write_new(item, key, self.dest)
        ledger = json.loads(self.ledger.read_text())
        ledger[key] = dict(
            sha256=mem.lessons.digest(self.dest / (key + ".yaml")),
            state="adopted" if approved else "pending",
            skills=["skill"],
            reason="test only",
            review_by="2027-01-01",
            reviewed_on=reviewed_on or f"2026-11-{day:02d}",
        )
        self.ledger.write_text(json.dumps(ledger))
        return key

    def advice(self, **kw):
        return mem.recommend(self.query, root=self.root, **kw)

    def test_roundtrip_and_negative_transfer(self):
        self.assertIsNone(self.advice()["prior"])
        good = self.insert(1, 0.6)
        self.assertEqual(self.advice()["route"], "probe")
        self.assertEqual(self.advice(cost=0.9)["route"], "avoid")
        self.assertEqual(self.advice(cost=0.5)["route"], "review")
        bad = self.insert(2, -0.15)
        self.insert(3, 5.0)
        advisory = self.advice(probes=[bad])
        self.assertEqual(advisory["route"], "avoid")
        self.assertLess(advisory["posterior"], advisory["prior"])
        self.assertEqual([x["id"] for x in advisory["evidence"]], [good, bad])
        self.assertFalse(advisory["deployment_permitted"])
        with self.assertRaises(ValueError):
            self.advice(probes=[bad, bad])

    def test_batch_cost_noise_and_index_validation(self):
        self.insert(1, 0.6)
        targets = [self.query, self.query]
        first, second = mem.recommend_many(targets, root=self.root, costs=[0.0, 0.45], noise=0.2)
        self.assertAlmostEqual(first["net_lower"] - second["net_lower"], 0.45)
        self.assertEqual(second, self.advice(cost=0.45, noise=0.2))
        self.assertGreater(first["sd"], self.advice()["sd"])
        self.assertEqual([first["route"], second["route"]], ["probe", "review"])
        for kwargs in (
            dict(costs=[0.5]),
            dict(costs=[0.0, True]),
            dict(costs=[0.0, -1]),
            dict(costs=[1.0, float("inf")]),
            dict(noise=float("nan")),
            dict(noise=0),
        ):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                mem.recommend_many(targets, root=self.root, **kwargs)

    def test_no_history_direct_probe_and_late_negative(self):
        key = self.insert(1, 0.6, reviewed_on="2026-11-02")
        recommendation = self.advice(probes=[key], cost=0.1, noise=0.2)
        self.assertIsNone(recommendation["prior"])
        self.assertAlmostEqual(recommendation["posterior"], 0.6 / 1.04)
        self.assertAlmostEqual(recommendation["sd"], (0.04 / 1.04) ** 0.5)
        self.assertAlmostEqual(
            recommendation["net_lower"], 0.6 / 1.04 - 1.96 * (0.04 / 1.04) ** 0.5 - 0.1
        )
        with self.assertRaisesRegex(ValueError, "cutoff"):
            self.advice(probes=[key], before="2026-11-02")
        rejected = self.insert(3, -0.35, decision="rejected")
        self.assertEqual(self.advice(probes=[key])["route"], "avoid")
        self.assertEqual(self.advice(probes=[key], before="2026-11-03")["route"], "probe")
        losses = self.advice(probes=[rejected], exclude=[key])
        self.assertLess(losses["posterior"], 0.0)
        self.assertEqual(losses["route"], "avoid")
        mismatch = self.insert(4, 0.9, matched=False, decision="rejected")
        self.assertIsNone(self.advice(probes=[mismatch], exclude=[key])["posterior"])

    def test_reserializing_a_receipt_does_not_create_new_evidence(self):
        self.insert(1, 0.6)
        self.insert(2, 0.6)
        rows = mem.inventory(self.root)
        for r in rows:
            r["samples"][0]["canonical_sha256"] = "c" * 64
        with patch.object(mem, "inventory", return_value=rows):
            with self.assertRaisesRegex(ValueError, "duplicate measurement"):
                self.advice()
            self.assertIsNone(self.advice(exclude=[rows[1]["id"]])["prior"])
            with self.assertRaisesRegex(ValueError, "overlapping evidence"):
                mem.compare(rows[0]["id"], rows[1]["id"], root=self.root)
            self.assertEqual(mem.holdout(self.root)["eligible"], 0)

    def test_pending_duplicate_and_drift(self):
        p = self.insert(1, 25.0, approved=False)
        self.assertIsNone(self.advice()["prior"])
        with self.assertRaises(ValueError):
            self.advice(probes=[p])
        key = self.insert(2, 0.4)
        file = self.dest / (key + ".yaml")
        clone = key + "-clone"
        alias = self.dest / (clone + ".yaml")
        alias.write_text(file.read_text().replace(key, clone))
        ledger = json.loads(self.ledger.read_text())
        ledger[clone] = dict(ledger[key], sha256=mem.lessons.digest(alias))
        self.ledger.write_text(json.dumps(ledger))
        with self.assertRaisesRegex(ValueError, "duplicate measurement"):
            self.advice()
        for path in (file, alias):
            path.write_text(path.read_text().replace("gain: 0.4", "gain: 99.0"))
        self.assertIsNone(self.advice()["prior"])

    def test_rejection_blocks_only_its_own_scope(self):
        self.insert(1, 0.5)
        self.insert(2, 1.2, matched=False, decision="rejected")
        self.assertEqual(self.advice()["route"], "avoid")
        self.assertAlmostEqual(self.advice()["nearest_gain"], 0.5)
        self.query["model"] = "next"
        self.assertNotEqual(self.advice()["route"], "avoid")
        for key in mem.SCOPE:
            with self.subTest(key=key):
                q = dict(self.query, **{key: 1 if key == "tp" else "other"})
                self.assertIsNone(mem.recommend(q, root=self.root)["prior"])
        self.query["knob"] = 512
        self.assertIsNone(self.advice()["prior"])

    def test_later_review_same_day_and_future_isolation(self):
        old = self.insert(1, 0.7)
        self.insert(2, 10.0, reviewed_on="2026-11-06")
        self.insert(3, 0.5)
        self.insert(3, 0.6, name="parallel")
        self.insert(4, 0.4)
        self.assertEqual(self.advice(before="2026-11-03")["nearest_id"], old)
        history = mem.holdout(self.root)
        self.assertEqual(history["eligible"], 4)
        self.assertEqual(set(history["mae"]), {"default_gain", "nearest_gain", "prior"})
        for trial in history["trials"]:
            if trial["date"] == "2026-11-03":
                self.assertEqual(trial["train_ids"], [old])

    def test_training_expires_after_the_prediction_day_without_reviving_for_live_use(self):
        source = self.insert(1, 0.6)
        first = self.insert(3, 0.4)
        second = self.insert(4, 0.4)
        ledger = json.loads(self.ledger.read_text())
        ledger[source]["review_by"] = "2026-11-03"
        self.ledger.write_text(json.dumps(ledger))
        observed = {t["id"]: t["train_ids"] for t in mem.holdout(self.root)["trials"]}
        self.assertEqual(observed, {first: [source], second: [first]})
        self.assertIsNone(self.advice(before="2026-11-03")["prior"])
        self.assertEqual(mem.inventory(self.root)[0]["review"], "expired")

    def test_future_plan_uses_only_reviews_valid_through_that_day(self):
        source = self.insert(1, 0.6)
        self.assertEqual(self.advice(before="2027-01-01")["nearest_id"], source)
        self.assertIsNone(self.advice(before="2027-01-02")["prior"])
        with self.assertRaisesRegex(ValueError, "probe outside requested cutoff"):
            self.advice(before="2027-01-02", probes=[source])
        ledger = json.loads(self.ledger.read_text())
        del ledger[source]["reviewed_on"]
        self.ledger.write_text(json.dumps(ledger))
        self.assertIsNone(self.advice(before="2027-01-01")["prior"])

    def test_structure_screen_and_cold_model_holdout(self):
        structure = dict(
            hidden_size=5120,
            num_hidden_layers=64,
            num_attention_heads=40,
            num_key_value_heads=8,
            linear_layers=48,
            full_layers=16,
            num_experts=0,
            mtp_layers=1,
        )
        self.query["structure"] = structure
        earlier = self.insert(
            1,
            0.8,
            target=dict(self.query, model="older", structure=dict(structure, hidden_size=4096)),
        )
        advice = self.advice()
        self.assertEqual(advice["route"], "probe")
        self.assertEqual(advice["nearest_id"], earlier)
        self.assertGreater(advice["evidence"][0]["distance"], 0.15**2)
        for delta in (
            dict(num_experts=64),
            dict(hidden_size=20000),
            dict(mtp_layers=0),
            dict(linear_layers=0, full_layers=64),
            dict(linear_layers=16, full_layers=48),
        ):
            q = dict(self.query, structure=dict(structure, **delta))
            self.assertIsNone(mem.recommend(q, root=self.root)["prior"])
        q = dict(self.query, structure=dict(structure, num_hidden_layers=100))
        with self.assertRaises(ValueError):
            mem.recommend(q, root=self.root)
        self.insert(2, 0.4)
        self.insert(3, 0.3)
        replay = mem.holdout(self.root, cross_model_only=True)
        self.assertEqual(replay["eligible"], 2)
        self.assertEqual(replay["trials"][-1]["train_ids"], [earlier])
        del self.query["structure"]
        self.assertIsNone(self.advice()["prior"])

    def test_reject_invalid_bindings_and_teaching_material(self):
        base = dict(
            schema="model-tuning-experiment/v1",
            status="completed",
            decision="accepted",
            artifacts=["sha256:" + "a" * 64],
        )
        for patch_row in (dict(artifacts=[]), dict(scope="synthetic demo"), dict(fixture=True)):
            with self.assertRaises(ValueError):
                mem.attach(
                    dict(base, **patch_row), self.query, gain=0.1, matched=True, evidence="a" * 64
                )
        for gain, ok in [(float("nan"), True), (2.0, False), (True, True)]:
            with self.assertRaises(ValueError):
                mem.attach(base, self.query, gain=gain, matched=ok, evidence="a" * 64)
        for field in (dict(soc="CPU"), dict(workload="cpu-reference-v1:abcdef")):
            with self.assertRaises(ValueError):
                mem.attach(
                    base, dict(self.query, **field), gain=0.1, matched=True, evidence="a" * 64
                )

    def test_batch_reads_one_snapshot_in_candidate_order(self):
        self.insert(1, 0.6)
        with patch.object(mem, "inventory", wraps=mem.inventory) as read:
            answers = mem.recommend_many(
                [dict(self.query, strategy="gdn"), self.query], root=self.root
            )
            read.assert_called_once_with(self.root)
        self.assertEqual([r["route"] for r in answers], ["review", "probe"])

    def test_service_label_recomputed_against_frozen_pair(self):
        trial = dict(
            schema="model-tuning-experiment/v1",
            status="completed",
            decision="accepted",
            artifacts=["sha256:" + "a" * 64],
            environment=self.query,
            protocol=dict(name="paired-stream-v1", case_sha256="b" * 64),
            results=dict(
                training_scope="paired-stream-v1",
                case_sha256="b" * 64,
                control={"throughput_tps": 100},
                treatment={"throughput_tps": 125},
                gain=0.25,
                hard_failures=[],
                screening_pass=True,
            ),
        )
        target = dict(self.query, workload="service:" + "c" * 64)

        def bind():
            return mem.attach(trial, target, gain=0.25, matched=True, evidence="a" * 64)

        self.assertEqual(bind()["switch_memory"]["gain"], 0.25)
        for field, value in (
            ("treatment", {"throughput_tps": 105}),
            ("screening_pass", False),
            ("case_sha256", "d" * 64),
            ("hard_failures", ["quality"]),
        ):
            with patch.dict(trial["results"], {field: value}), self.assertRaises(ValueError):
                bind()
        with patch.dict(target, {"dtype": "FP16"}), self.assertRaises(ValueError):
            bind()

    def test_comparison_uses_only_source_for_prediction(self):
        first = self.insert(1, 0.2)
        second = self.insert(1, 3.0, name="second")
        other = self.insert(3, 0.9, target=dict(self.query, model="other"))
        row = mem.compare(first, second, root=self.root)["pairs"][0]
        self.assertAlmostEqual(row["prediction"], 0.2 / 1.01)
        self.assertEqual(row["measured"], 3.0)
        for invalid in (first, other):
            with self.assertRaises(ValueError):
                mem.compare(first, invalid, root=self.root)

    def test_real_archives_and_boundaries(self):
        rows = {r["id"]: r for r in mem.inventory()}
        key = "exp-20261229-switch-"
        self.assertEqual(len(rows[key + "cch910"]["screening_only"]), 6)
        self.assertEqual(len(rows[key + "engine"]["screening_only"]), 5)
        self.assertFalse(rows[key + "engine"]["samples"])
        sample = json.loads((ROOT / "configs/switch_memory_target.json").read_text())
        ref = mem.recommend(sample)
        self.assertGreaterEqual(len(ref["evidence"]), 2)
        self.assertAlmostEqual(ref["evidence"][0]["gain"], 0.33724411)
        self.assertTrue(all(v["same_model_only"] for v in ref["evidence"]))
        self.assertIsNone(mem.recommend(dict(sample, model="unseen"))["prior"])
        self.assertIsNone(mem.recommend(sample, before="2026-12-21")["prior"])
