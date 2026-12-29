"""Chronological counterexamples in temporary review ledgers, never service results."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_joint_contract as jc
    import switch_joint_evidence as evidence
    import switch_joint_transfer as transfer
    import switch_memory as memory
    from switch_joint_holdout import holdout
    from switch_record import write_new
    from switch_trial import digest
    import switch_joint_transfer_cases as base
finally:
    sys.path.pop(0)


class JointHoldout(unittest.TestCase):
    def setUp(self):
        self.f = base.TransferTests()
        self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.cases = {}

    def add(
        self,
        day,
        model,
        *,
        review=None,
        weight=None,
        ms=100,
        bad=False,
        mixed=False,
        pending=False,
        soc=None,
        content=None,
        implementation=None,
    ):
        f = self.f
        key = f"exp-202611{day:02d}-{model.lower()}"
        case = deepcopy(f.case)
        w = case["workloads"][0]
        case["workloads"] = [w]
        case["model"].update(
            name=model, weight_index_sha256=digest(weight or model), config_sha256=digest([model])
        )
        if soc:
            case["hardware"]["soc"] = soc
        if mixed:
            case["traffic"] = [
                dict(workload_sha256=digest(w), concurrency=1, arrivals_ms=[0], cache_hit_rate=0)
            ]
        self.cases[key] = case
        policy = dict(f.policy, references=[digest([model, w])], case_sha256=digest(case))
        if implementation:
            policy.update(
                transition_sha256=digest(["review", key]),
                implementation_sha256=digest(implementation),
            )
        arms, trace, wall = {}, {}, {}
        for arm, duration in (("control", 160), ("treatment", ms)):
            rate = 16000 / duration
            arms[arm] = dict(ttft_ms=1, tpot_ms=1, throughput_tps=rate)
            wall[arm] = [dict(wall_ms=duration, tokens=16, throughput_tps=rate) for _ in range(3)]
            trace[arm] = [
                dict(
                    **arms[arm],
                    tokens=16,
                    start_ms=0,
                    end_ms=duration,
                    cached_tokens=0,
                    cache_hit_rate=0,
                    queue_p95_ms=0,
                )
                for _ in range(3)
            ]
        cell = dict(workload=w, **arms, **jc.score_cell(*arms.values(), policy))
        if mixed:
            cell["trace"] = trace
        score = jc.summarize([cell], policy, wall=wall if mixed else None)
        if bad:
            score["margins"] = None
        row = dict(
            evidence=digest(key),
            content_sha256=digest(content or ["streams", key]),
            candidate=digest(f.cfg),
            cells=[cell],
            hard_failures=["quality"] if bad else [],
            screening_pass=not bad and score["relative_pass"],
            **score,
        )
        if mixed:
            row["wall"] = wall
        request = dict(
            candidate=digest(f.cfg),
            treatment=f.cfg,
            case_sha256=digest(case),
            policy_sha256=digest(policy),
        )
        record = evidence.proposal(case, policy, f.profile, request, row)
        if row["screening_pass"]:
            record["decision"] = "accepted"
        write_new(record, key, f.dest)
        ledger = json.loads(f.ledger.read_text())
        ledger[key] = dict(
            sha256=memory.lessons.digest(f.dest / (key + ".yaml")),
            state="pending" if pending else "adopted",
            skills=["skill"],
            reason="test only",
            review_by="2027-01-01",
            reviewed_on=f"2026-11-{review or day:02d}",
        )
        f.ledger.write_text(json.dumps(ledger))
        return key

    def report(self, **kw):
        return holdout(self.f.root, **kw)

    def test_isolate_activation_without_excluding_a_compatible_new_checkpoint(self):
        source = self.add(1, "A", implementation="runtime1")
        self.add(2, "B", implementation="runtime2", bad=True)
        self.add(3, "Legacy", bad=True)
        self.add(4, "New", implementation="runtime1")
        trial = self.report()["trials"][-1]
        self.assertEqual(trial["train_ids"], [source])
        self.assertTrue(trial["attempts"]["calibrated"])
        f = self.f
        args = dict(transition_sha256=digest("one"), implementation_sha256=digest("runtime1"))

        def exact(**overrides):
            return jc.memory_target(f.case, dict(f.policy, **overrides), f.profile, f.cfg)

        self.assertNotEqual(exact(), exact(**args))
        self.assertNotEqual(exact(**args), exact(**dict(args, transition_sha256=digest("two"))))
        with self.assertRaisesRegex(ValueError, "incomplete transition identity"):
            exact(transition_sha256=digest("lonely"))

    def test_exact_key_misses_real_compatible_transfer_and_live_prior_agrees(self):
        a = self.add(1, "A")
        b = self.add(2, "B")
        # The exact workload digest includes checkpoint identity.
        self.assertEqual(memory.holdout(self.f.root, cross_model_only=True)["eligible"], 0)
        case = self.cases[b]
        policy = dict(
            self.f.policy,
            case_sha256=digest(case),
            references=[digest(["B", case["workloads"][0]])],
        )
        expected = transfer.priors(
            self.f.root, case, policy, self.f.profile, [self.f.cfg], before="2026-11-02"
        )[digest(self.f.cfg)]
        result = self.report(cost=0.01)
        self.assertEqual(result["common"]["count"], 1)
        last = result["trials"][-1]
        self.assertEqual(last["train_ids"], [a])
        self.assertEqual(last["predictions"]["calibrated"], expected["posterior"])
        self.assertAlmostEqual(result["common"]["mae"]["nearest"], 0)
        self.assertEqual(result["strategies"]["calibrated"]["abstained"], 1)
        self.assertIsNone(last["cost"]["window_card_seconds"])
        self.assertFalse(result["deployment_permitted"])

    def test_review_clock_same_day_same_model_alias_and_future_veto(self):
        source = self.add(1, "Source")
        self.add(2, "Late", review=9, bad=True)
        self.add(3, "Target", weight="old")
        self.add(4, "Alias", weight="same")
        self.add(5, "Other", soc="other")
        self.add(6, "Pending", pending=True)
        self.add(7, "Peer", bad=True)
        target = self.add(7, "TARGET", weight="same")
        self.add(8, "Future", bad=True)
        early = self.report(before="2026-11-08")
        late = self.report()
        for report in (early, late):
            trial = next(row for row in report["trials"] if row["id"] == target)
            self.assertEqual(trial["train_ids"], [source])
            self.assertIsNotNone(trial["predictions"]["calibrated"])
        self.assertEqual(early["targets"], 6)

    def test_quality_failures_are_harm_not_accuracy_labels_and_veto_later_transfer(self):
        self.add(1, "A")
        bad = self.add(2, "B", bad=True)
        self.add(3, "C")
        result = self.report()
        metrics = result["strategies"]["calibrated"]
        self.assertEqual(metrics["negative_transfers"], 1)
        self.assertIsNone(metrics["mae"])
        self.assertIsNone(result["trials"][1]["gain"])
        self.assertEqual(result["trials"][2]["blocked_by"], [bad])
        self.assertIsNone(result["trials"][2]["predictions"]["calibrated"])

    def test_negative_performance_is_scored_and_no_invented_costs(self):
        self.add(1, "A")
        self.add(2, "B", ms=200)
        result = self.report()
        self.assertAlmostEqual(result["common"]["mae"]["nearest"], 0.8)
        self.assertEqual(result["strategies"]["nearest"]["negative_transfers"], 1)
        self.assertEqual(result["strategies"]["zero"]["attempts"], 0)
        self.assertIsNone(result["trials"][1]["cost"]["onboarding_hours"])

    def test_small_positive_neighbor_can_still_trigger_abstention(self):
        source = self.add(1, "A", ms=150)
        self.add(2, "B")
        trial = self.report()["trials"][1]
        self.assertEqual(trial["nearest_id"], source)
        self.assertTrue(trial["attempts"]["nearest"])
        self.assertEqual(trial["abstention"], "uncertain_gain")
        self.assertIsNone(trial["predictions"]["calibrated"])
        self.assertEqual(self.report(cost=0.1)["trials"][1]["blocked_by"], [source])

    def test_duplicate_content_cannot_appear_under_a_different_identity(self):
        self.add(1, "A", content="old")
        target = self.add(2, "B", content="new")
        # Emulate two independently reviewed imports with different experiment IDs.
        path = self.f.dest / (target + ".yaml")
        text = path.read_text(encoding="utf-8").replace(digest("new"), digest("old"))
        path.write_text(text, encoding="utf-8")
        ledger = json.loads(self.f.ledger.read_text())
        ledger[target]["sha256"] = memory.lessons.digest(path)
        self.f.ledger.write_text(json.dumps(ledger))
        with self.assertRaisesRegex(ValueError, "duplicate evidence"):
            self.report()

    def test_mixed_needs_bound_private_case_and_only_charges_measured_windows(self):
        self.add(1, "A", mixed=True)
        b = self.add(2, "B", mixed=True)
        self.assertEqual(self.report()["common"]["count"], 0)
        result = self.report(cases=[self.cases[b]])
        self.assertEqual(result["common"]["count"], 1)
        self.assertAlmostEqual(result["trials"][1]["cost"]["window_card_seconds"], 3.12)
        self.assertNotIn("arrivals_ms", json.dumps(result))
        wrong = dict(self.cases[b], batch_timeout_ms=1)
        self.assertEqual(self.report(cases=[wrong])["common"]["count"], 0)

    def test_empty_ledger_and_invalid_options(self):
        result = self.report()
        self.assertEqual(result["targets"], 0)
        self.assertIsNone(result["strategies"]["calibrated"]["coverage"])
        for options in (dict(noise=0), dict(cost=-1), dict(cost=True), dict(before="invalid")):
            with self.subTest(options=options), self.assertRaises(ValueError):
                self.report(**options)
