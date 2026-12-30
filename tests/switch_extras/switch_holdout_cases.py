"""Chronological counterexamples in temporary review ledgers, never service results."""

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_joint_contract as jc
    import switch_joint_accounting as accounting_log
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
        clock = patch.object(accounting_log, "date", base.Clock)
        clock.start()
        self.addCleanup(clock.stop)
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
        payload=None,
        tokenizer="same",
        transition=None,
        prepared=None,
    ):
        f = self.f
        key = f"exp-202611{day:02d}-{model.lower()}"
        case = deepcopy(f.case)
        w = case["workloads"][0]
        case["workloads"] = [w]
        case["model"].update(
            name=model, weight_index_sha256=digest(weight or model), config_sha256=digest([model])
        )
        if prepared:
            case = deepcopy(prepared)
            w = case["workloads"][0]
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
                transition_sha256=transition or digest(["review", key]),
                implementation_sha256=digest(implementation),
            )
        if payload:
            policy.update(weights_sha256=digest(payload), tokenizer_bundle_sha256=digest(tokenizer))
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
        if "chunked_prefill" in case:
            request["chunked_prefill"] = case["chunked_prefill"]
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

    def account(self, *keys):
        data = dict(schema="switch-joint-accounting/v1", entries=[], reviews={})
        for key in keys:
            path = self.f.dest / (key + ".yaml")
            record = memory.lessons.mapping(path.read_text(encoding="utf-8"), path.name)
            p = record["protocol"]
            day = int(key.split("-")[1][-2:])
            ns = int(datetime(2026, 11, day, 9, tzinfo=timezone.utc).timestamp()) * 10**9
            row = dict(
                experiment_id=key,
                author="collector",
                record_sha256=memory.lessons.digest(path),
                transition_sha256=p["transition_sha256"],
                reservation=dict(
                    lease_sha256=digest(["lease", key]),
                    events=[
                        dict(
                            event="start",
                            ns=ns,
                            workload=p["request_sha256"],
                            skill=p["implementation_sha256"],
                        ),
                        dict(event="allocate", ns=ns + 1, cards=4),
                        dict(event="release", ns=ns + 5_000_000_001),
                        dict(
                            event="first-pass",
                            ns=ns + 6_000_000_000,
                            evidence=record["results"]["content_sha256"],
                        ),
                    ],
                ),
            )
            data["entries"].append(row)
            data["reviews"][key] = dict(
                sha256=digest(row),
                state="adopted",
                reviewer="auditor",
                reviewed_on="2026-11-12",
                review_by="2027-01-01",
            )
        return data

    def test_accounting_keeps_window_cost_and_billed_time_separate(self):
        key = self.add(1, "A", mixed=True, implementation="active")
        base = self.report()
        self.assertIsNone(base["trials"][0]["cost"]["total_card_seconds"])
        data = self.account(key)
        report = self.report(accounting=data)
        observed = report["trials"][0]["cost"]
        self.assertAlmostEqual(observed["window_card_seconds"], 3.12)
        self.assertEqual(observed["total_card_seconds"], 20.0)
        self.assertIsNone(observed["onboarding_hours"])
        self.assertEqual(base["strategies"], report["strategies"])
        self.assertNotIn("events", json.dumps(report))
        self.assertNotIn("accounting", base)

    def test_flagged_estimates_and_fixtures_are_never_measured_costs(self):
        key = self.add(1, "A", mixed=True, implementation="active")
        for loc in ("bundle", "entry", "approval"):
            data = self.account(key)
            row, review = data["entries"][0], data["reviews"][key]
            where = dict(bundle=data, entry=row, approval=review)
            where[loc]["synthetic"] = True
            review["sha256"] = digest(row)
            with self.subTest(loc=loc), self.assertRaises(ValueError):
                self.report(accounting=data)

    def test_review_clock_no_self_approval_and_resealing_cannot_hide_drift(self):
        key = self.add(1, "A", implementation="active")
        bundle = self.account(key)
        early = self.report(accounting=bundle, before="2026-11-12")
        self.assertIsNone(early["trials"][0]["cost"]["total_card_seconds"])
        for bad in (
            "self",
            "changed",
            "late",
            "record",
            "transition",
            "workload",
            "skill",
            "evidence",
            "unreleased",
            "small",
            "clock",
            "bool",
        ):
            altered = deepcopy(bundle)
            row = altered["entries"][0]
            events = row["reservation"]["events"]
            review = altered["reviews"][key]
            if bad == "self":
                review["reviewer"] = row["author"]
            elif bad == "changed":
                review["sha256"] = digest(bad)
            elif bad == "late":
                for event in events:
                    event["ns"] += 15 * 86400 * 10**9
            elif bad in ("record", "transition"):
                row[bad + "_sha256"] = digest(bad)
            elif bad in ("workload", "skill", "evidence"):
                events[-1 if bad == "evidence" else 0][bad] = digest(bad)
            elif bad == "unreleased":
                events.pop(2)
            elif bad == "small":
                events[1]["cards"] = 1
            elif bad == "clock":
                events[2]["ns"] = events[0]["ns"]
            else:
                events[1]["ns"] = True
            if bad != "changed":
                review["sha256"] = digest(row)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.report(accounting=altered)

    def test_duplicate_lease_and_reservation_shorter_than_execution_rejected(self):
        a = self.add(1, "A", mixed=True, implementation="active")
        b = self.add(2, "B", mixed=True, implementation="active")
        for bad in ("duplicate", "short"):
            bundle = self.account(a, b)
            first, second = bundle["entries"]
            if bad == "duplicate":
                second["reservation"]["lease_sha256"] = first["reservation"]["lease_sha256"]
            else:
                events = second["reservation"]["events"]
                events[2]["ns"] = events[1]["ns"] + 1
            bundle["reviews"][b]["sha256"] = digest(second)
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                self.report(accounting=bundle)

    def test_per_arm_reservations_need_both_warmups_and_all_rounds(self):
        key = self.add(1, "A", mixed=True, implementation="active")
        bundle = self.account(key)
        row = bundle["entries"][0]
        start, _, _, end = row["reservation"]["events"]
        events = [start]
        # 4 rounds x 2 arms. Include the two warmup allocations.
        for i in range(8):
            at = start["ns"] + i * 500_000_000
            events.extend(
                [
                    dict(event="allocate", ns=at, cards=4),
                    dict(event="release", ns=at + 250_000_000),
                ]
            )
        events.append(end)
        row["reservation"]["events"] = events
        bundle["reviews"][key]["sha256"] = digest(row)
        path = self.f.root / "private.json"
        path.write_text(json.dumps(bundle), encoding="utf-8")
        result = self.report(accounting=path)
        self.assertEqual(result["trials"][0]["cost"]["total_card_seconds"], 8)
        del events[1:5]
        bundle["reviews"][key]["sha256"] = digest(row)
        with self.assertRaisesRegex(ValueError, "incomplete reservation"):
            self.report(accounting=bundle)

    def test_expired_reviews_remain_visible_only_in_their_historical_window(self):
        key = self.add(1, "A", implementation="active")
        bundle = self.account(key)
        review = bundle["reviews"][key]
        review["review_by"] = "2026-11-15"
        self.assertIsNone(self.report(accounting=bundle)["trials"][0]["cost"]["total_card_seconds"])
        early = self.report(accounting=bundle, before="2026-11-16")
        self.assertEqual(early["trials"][0]["cost"]["total_card_seconds"], 20.0)
        review["state"] = "pending"
        pending = self.report(accounting=bundle, before="2026-11-16")
        self.assertEqual(pending["accounting"]["reservations"], 0)

    def test_task_envelope_cannot_backdate_allocations_or_late_evidence(self):
        source = self.add(1, "A", implementation="active")
        target = self.add(4, "T", implementation="active")
        for days in ((0, 4, 4, 4), (0, 0, 3, 3), (-1, -1, -1, 0), (0, 0, 0, 1)):
            bundle = self.account(source, target)
            entry = bundle["entries"][0]
            for event, shift in zip(entry["reservation"]["events"], days):
                event["ns"] += shift * 86400 * 10**9
            bundle["reviews"][source]["sha256"] = digest(entry)
            with self.subTest(days=days), self.assertRaisesRegex(ValueError, "date"):
                self.report(accounting=bundle, budget_card_ns=40 * 10**9)

    def test_late_independent_billing_is_allowed_after_a_complete_reviewed_run(self):
        source = self.add(1, "A", review=2, implementation="active")
        target = self.add(4, "T", implementation="active")
        bundle = self.account(source, target)
        entry = bundle["entries"][0]
        entry["reservation"]["events"][-1]["ns"] += 86400 * 10**9
        bundle["reviews"][source]["sha256"] = digest(entry)
        report = self.report(accounting=bundle, budget_card_ns=40 * 10**9)
        self.assertEqual(report["trials"][-1]["train_ids"], [source])
        self.assertEqual(report["budget"]["targets"], 2)

    def test_release_at_midnight_is_not_an_allocation_on_the_new_day(self):
        source = self.add(1, "A", implementation="active")
        bundle = self.account(source)
        entry = bundle["entries"][0]
        start, allocate, release, _ = entry["reservation"]["events"]
        midnight = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp()) * 10**9
        start["ns"] = midnight - 6 * 10**9
        allocate["ns"] = midnight - 5 * 10**9
        release["ns"] = midnight
        bundle["reviews"][source]["sha256"] = digest(entry)
        with self.assertRaisesRegex(ValueError, "experiment date"):
            self.report(accounting=bundle)

    def test_long_warmups_cannot_cover_missing_fixed_arm_time(self):
        key = self.add(1, "A", implementation="active")
        bundle = self.account(key)
        row = bundle["entries"][0]
        start, _, _, end = row["reservation"]["events"]
        events = [start]
        for i in range(8):
            at = start["ns"] + i * 500_000_000
            duration = 400_000_000 if i < 2 else 1
            events.extend(
                [
                    dict(event="allocate", ns=at, cards=4),
                    dict(event="release", ns=at + duration),
                ]
            )
        events.append(end)
        row["reservation"]["events"] = events
        bundle["reviews"][key]["sha256"] = digest(row)
        with self.assertRaisesRegex(ValueError, "shorter than fixed windows"):
            self.report(accounting=bundle)

    def test_onboarding_uses_active_time_and_rechecks_transition(self):
        import switch_onboarding_cases as fixtures

        fixture = fixtures.Onboarding()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture.case["workloads"] = fixture.case["workloads"][:1]
        fixture.case.pop("baseline_goals", None)
        fixture.work = work = fixture.route()["integration_request"]
        effort = fixture.adopt(fixture.proposal(fixture.packet()))
        effort["reviews"]["row"]["review_by"] = "2027-01-01"
        integration = dict(
            scope="service",
            binding_sha256=digest("binding"),
            review_sha256=digest("review"),
            result_sha256=digest("result"),
            runtime_sha256=self.f.policy["runtime_sha256"],
        )
        baseline = digest("baseline")
        key = self.add(
            1,
            "A",
            prepared=fixture.case,
            implementation=[work["selected"], integration["binding_sha256"]],
            transition=digest([digest([work, integration]), baseline]),
        )
        bundle = self.account(key)
        row = bundle["entries"][0]
        row["onboarding"] = dict(
            task="task-row",
            catalog=fixture.catalog,
            effort=effort,
            manifest_sha256=digest(work),
            integration=integration,
            baseline_sha256=baseline,
        )
        bundle["reviews"][key]["sha256"] = digest(row)
        result = self.report(accounting=bundle)
        # 13h elapsed, 11h active work and a separate 20 card-second allocation.
        self.assertEqual(result["trials"][0]["cost"]["onboarding_hours"], 11)
        self.assertEqual(result["trials"][0]["cost"]["total_card_seconds"], 20)
        for field in ("task", "baseline_sha256", "manifest_sha256", "binding_sha256"):
            altered = deepcopy(bundle)
            entry = altered["entries"][0]
            component = entry["onboarding"]
            if field == "binding_sha256":
                component = component["integration"]
            component[field] = digest("changed")
            altered["reviews"][key]["sha256"] = digest(entry)
            with self.subTest(field=field), self.assertRaises(ValueError):
                self.report(accounting=altered)

        # If the source later expires, its journal still belongs to the
        # dependency. The next target has no independent hours to count.
        target = self.add(
            4,
            "A",
            prepared=fixture.case,
            implementation=[work["selected"], integration["binding_sha256"]],
            transition=digest([digest([work, integration]), baseline]),
        )
        reviews = json.loads(self.f.ledger.read_text())
        reviews[key]["review_by"] = "2026-11-04"
        self.f.ledger.write_text(json.dumps(reviews))
        combined = self.account(target)
        combined["entries"].extend(bundle["entries"])
        combined["reviews"].update(bundle["reviews"])
        result = self.report(accounting=combined, budget_card_ns=40 * 10**9)
        self.assertEqual(result["trials"][0]["exact_ids"], [key])
        self.assertEqual(result["budget"]["history_onboarding_hours"], 11)
        self.assertIsNone(result["budget"]["target_onboarding_hours"])
        self.assertIsNone(result["budget"]["onboarding_hours"])
        self.assertEqual(result["accounting"]["onboarding_tasks"], 1)

    def test_tensor_identity_separates_aliases_and_shared_indexes(self):
        opts = dict(implementation="v1", weight="same-index")
        src = self.add(1, "A", payload="a", **opts)
        self.add(2, "B", payload="b", tokenizer="different", **opts)
        self.add(3, "Legacy", implementation="v1")
        self.add(4, "Alias", weight="different", implementation="v1", payload="c")
        self.add(5, "C", payload="c", **opts)
        last = self.report()["trials"][-1]
        self.assertEqual(last["train_ids"], [src])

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
