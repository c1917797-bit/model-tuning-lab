"""Paired all-width profile replay from the original lengths with synthetic CSV clocks."""

from contextlib import redirect_stdout
from copy import deepcopy
import csv
import hashlib
from io import StringIO
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_rewrite_budget_cases import checked_entries, traced_fixture, example_price
from switch_joint_cases import Decisions
from switch_rewrite_timing_cases import _mixed, _group, _rank

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_joint as joint
    import switch_rewrite_budget as budget
    import switch_rewrite_preflight as prep
    import switch_rewrite_clock as clock
    import switch_rewrite_diagnosis as diagnosis
    import switch_rewrite_msprof as link
    import switch_rewrite_probe as probe
    from switch_trial import digest


def _write(root, arm, kind):
    text = StringIO()
    table = csv.writer(text)
    table.writerow(
        [
            "Device_id",
            "Kernel Name",
            "OP Type",
            "Kernel Type",
            "Start Time(ns)",
            "Duration(ns)",
            "Input Shapes",
            "Input Data Types",
            "Synthetic",
        ]
    )
    devices = []
    clocks = []
    for r in range(4):
        offset = (r + 1) * 10000
        active = False
        for g in arm["groups"]:
            for step in g["execution"]["ranks"][r]["steps"]:
                active = True
                start = step["start_ns"] + offset + 5
                if kind == "compute":
                    table.writerow(
                        [
                            r,
                            "SiluMul",
                            "SiluMul",
                            "AI_VECTOR_CORE",
                            start,
                            900,
                            "16,64;16,64",
                            "FLOAT;FLOAT",
                            "true",
                        ]
                    )
                else:
                    table.writerow(
                        [r, "HcclAllReduce", "HcclAllReduce", "HCCL", start, 900, "", "", "true"]
                    )
        devices.append(dict(device=r, rank=r, idle=not active))
        clocks.append(
            dict(
                schema=clock.SCHEMA,
                max_drift_ppm=0,
                anchors=[dict(device_ns=t + offset, host_ns=t, error_ns=0) for t in (0, 10**14)],
            )
        )
    data = text.getvalue().encode()
    file = root / ("kernel_details_" + arm["sample_sha256"] + ".csv")
    file.write_bytes(data)
    return dict(
        sample_sha256=arm["sample_sha256"],
        activation_sha256=arm["activation_sha256"],
        files=[dict(path=file.name, sha256=hashlib.sha256(data).hexdigest(), devices=devices)],
        clocks=clocks,
    )


def build(root, plan, receipts, *, flip=False, lead_ns=0):
    price = example_price(plan)
    req = probe.request(plan, price, limit_ns=10**17, overhead_ns=10**9)
    records = []
    cursor = 1000
    for cell, repeat, name in probe.sequence(req):
        width = cell["batch"]
        index = (1, 5, 8, 16).index(width)

        def original(rec):
            return next(a for a in rec["batches"][index]["rounds"][repeat] if a["name"] == name)

        arm = {k: v for k, v in original(receipts[0]).items() if k != "groups"}
        arm.update(
            measurement_purpose="msprof",
            sample_sha256=link.metrics.sample_id(arm["arm_sha256"], "msprof", arm["sample_nonce"]),
            activation_sha256=digest(["independent-probe", arm["activation_sha256"]]),
        )
        arm["groups"] = []
        for rec in receipts:
            for i in cell["indices"][rec["section"]]:
                g = deepcopy(original(rec)["groups"][i])
                g["start_ns"] = cursor
                event = g["execution"]
                event.update(
                    group_index=len(arm["groups"]),
                    activation_sha256=arm["activation_sha256"],
                    sample_sha256=arm["sample_sha256"],
                )
                output = [[] for row in g["requests"]]
                for rank in event["ranks"]:
                    for j, step in enumerate(rank["steps"]):
                        a = cursor + lead_ns + 10 + 1000 * j
                        step.update(start_ns=a, end_ns=a + 920)
                        for slot, _, _, n in step["slots"]:
                            output[slot].extend([a + 945 + k for k in range(n)])
                for row, stamps in zip(g["requests"], output):
                    row.update(
                        first_ns=stamps[0],
                        last_ns=stamps[-1],
                        visible_ns=stamps,
                        end_ns=stamps[-1] + 10,
                    )
                cursor = max(r["end_ns"] for r in g["requests"]) + 50
                arm["groups"].append(g)
        # Flip warmups relative to measured repetitions to catch contamination.
        compute = (name == "new_native") ^ (repeat < plan["warmups"]) ^ flip
        spec = _write(root, arm, "compute" if compute else "communication")
        records.append(
            dict(
                arm=arm,
                export=spec,
                started_ns=arm["groups"][0]["start_ns"] - 1,
                released_ns=cursor - 1,
            )
        )
    bundle = dict(schema=probe.BUNDLE, request=req, records=records)
    (root / probe.MANIFEST).write_text(json.dumps(bundle), encoding="utf-8")
    return bundle


def make_case(bundle):
    case = deepcopy(bundle["request"]["plan"]["preflight"]["profiles"]["new"])
    case["baseline"] = deepcopy(
        bundle["request"]["plan"]["preflight"]["profiles"]["configs"]["new_native"]
    )
    case["workloads"] = [dict(input_tokens=1024, output_tokens=16, batch=16, weight=1)]
    case["space"] = {k: [v] for k, v in case["baseline"].items()}
    case["space"].update(prefill_chunk=[1024, 2048, 4096, 8192], kv_cache_gib=[8, 16])
    case[link.PIN] = digest(bundle)
    return case


class PairedMsprof(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.root = Path(temp.name)
        cls.home = cls.root / "raw"
        cls.home.mkdir()
        cls.plan, cls.receipts = traced_fixture(checked_entries(cls.root)[0]["plan"])
        cls.bundle = build(cls.home, cls.plan, cls.receipts)
        cls.case = make_case(cls.bundle)
        cls.data = link.replay(cls.bundle, cls.home)

    def test_control_candidate_and_primary_tail_are_isolated(self):
        data = self.data
        self.assertTrue(data["synthetic"])
        self.assertFalse(data["performance_evidence"] or data["service_evidence"])
        self.assertEqual(data["observed_activations"], 32)
        for part, widths in data["sections"].items():
            self.assertEqual([w["batch"] for w in widths], [1, 5, 8, 16])
            for w in widths:
                change = w["change"]
                self.assertEqual((change["before"], change["after"]), ("compute", "communication"))
                self.assertTrue(change["shift"])
                self.assertFalse(change["speedup_proven"] or change["automatic_patch"])
                self.assertEqual(change["review_axes"], ["tp", "dp", "pp"])
                self.assertIsNone(change["work_fraction_delta"]["uncommitted_decode"])
                for arm in w["arms"].values():
                    self.assertEqual(arm["exposure"]["groups"], len(w["groups"]) * 3)
                if part == "batches":
                    self.assertEqual(len(w["groups"]), 3)
        hot = data["primary"]["new_native"]["hotspots"][0]
        self.assertEqual((hot["shape"], hot["dtype"]), ([16, 64], "float32"))
        self.assertEqual(hot["calls"], sum(hot["task_segments"]))
        self.assertNotIn("request_sha256", json.dumps(data))
        self.assertNotIn("input_ids_sha256", json.dumps(data))
        self.assertEqual(data["probe_sha256"], digest(self.bundle["request"]))

    def test_only_measured_native_primary_work_reaches_each_search_width(self):
        def encoded(data):
            profile = diagnosis.planning(self.case, self.plan, data)
            self.assertEqual(profile["schema"], "switch-rewrite-prior/v2")
            for w in profile["width_context"]:
                self.assertIsNone(w["work"]["uncommitted_decode"])
            return joint.rank.encode(self.case, self.case["baseline"], profile)

        before = encoded(self.data)
        isolated = deepcopy(self.data)
        # None of these are valid sources for a native prior.
        for section in ("coverage", "batches"):
            for row in isolated["sections"][section]:
                for name, arm in row["arms"].items():
                    if section == "coverage" or name == "new_optimized":
                        del arm["exposure"]["logical_work"]
        self.assertEqual(encoded(isolated), before)
        for row in isolated["sections"]["batches"]:
            work = row["arms"]["new_native"]["exposure"]["logical_work"]
            self.assertEqual(
                sum(r["first_output_tokens"] for r in work.values()),
                row["batch"] * len(row["groups"]) * self.plan["repeats"],
            )

    def test_equal_walls_different_drafts_change_candidate_interactions(self):
        def context(drafts):
            group = _mixed()
            group["execution"]["ranks"][0]["steps"][1]["slots"][0][2] = drafts
            view = diagnosis.exposure.analyze(group, [[[], [], []]])
            return dict(diagnosis._context(dict(exposure=view, uncertainty_ns=0)), batch=2)

        left, right = context(0), context(2)
        self.assertEqual(left["mixed"], right["mixed"])
        self.assertEqual(
            left["work"], dict(continued_input=0.2, mixed_decode=1 / 3, uncommitted_decode=0.0)
        )
        self.assertEqual(
            right["work"], dict(continued_input=0.2, mixed_decode=0.6, uncommitted_decode=0.4)
        )
        base = diagnosis.planning(self.case, self.plan, self.data)

        def encoded(cell, **changes):
            profile = dict(base, width_context=[cell])
            return joint.rank.encode(self.case, dict(self.case["baseline"], **changes), profile)

        self.assertNotEqual(encoded(left), encoded(right))
        no_mixed = dict(right, work=dict(right["work"], mixed_decode=left["work"]["mixed_decode"]))
        self.assertEqual(encoded(left, mtp=0), encoded(no_mixed, mtp=0))
        self.assertNotEqual(encoded(left, mtp=2), encoded(no_mixed, mtp=2))
        no_cont = dict(right, work=dict(right["work"], continued_input=0))
        self.assertNotEqual(encoded(right), encoded(no_cont))
        for cell in (no_cont, right):
            profile = dict(base, width_context=[cell])
            cfg = self.case["baseline"]
            self.assertEqual(
                diagnosis.interactions(profile, cfg, chunked=False),
                diagnosis.interactions(profile, dict(cfg, prefill_chunk=1), chunked=False),
            )
        lost = dict(left)
        del lost["work"]
        with self.assertRaisesRegex(ValueError, "partial scheduler"):
            diagnosis.interactions(dict(base, width_context=[right, lost]), cfg)
        for bad in (True, -1, 1.01, float("nan")):
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "invalid scheduler"):
                encoded(dict(left, work=dict(left["work"], mixed_decode=bad)))

    def test_pooled_continuation_is_weighted_by_tokens_and_missing_decode_stays_unknown(self):
        single = _group([140], _rank(0, 0, 0, 0, (110, 120, [[0, 5, 0, 1]])))
        first = diagnosis.exposure.analyze(single, [[[]]])
        work = diagnosis._work(first)
        self.assertEqual(work, dict(continued_input=0, mixed_decode=None, uncommitted_decode=None))
        second = diagnosis.exposure.analyze(_mixed(), [[[], [], []]])
        pooled = diagnosis.exposure.aggregate([first, second])
        self.assertEqual(
            diagnosis._work(pooled),
            dict(continued_input=0.1, mixed_decode=0.6, uncommitted_decode=0.4),
        )

    def test_changing_only_the_csv_rejects_an_unrelated_tied_layout(self):
        swapped = self.root / "swapped"
        swapped.mkdir()
        other = build(swapped, self.plan, self.receipts, flip=True)
        picks = []
        for bundle, folder in ((self.bundle, self.home), (other, swapped)):
            case = make_case(bundle)
            profile = link.profile(case, folder)
            policy = joint.defaults(case, profile)
            decision = joint.rank.plan(
                case, joint.switch_space.enumerate_space(case), profile, policy
            )["decision"]
            picks.append(decision)
        self.assertEqual(picks[0]["action"], "screen")
        self.assertEqual(picks[0]["request"]["treatment"]["prefill_chunk"], 8192)
        self.assertEqual(picks[1]["action"], "profile_review")
        self.assertEqual(picks[1]["review_axes"], ["tp", "dp", "pp"])
        self.assertNotIn("request", picks[1])

    def test_gp_uses_aligned_native_widths_after_two_independent_screens(self):
        trial = Decisions()
        trial.setUp()
        self.addCleanup(trial.doCleanups)
        trial.case = deepcopy(self.case)
        trial.profile = link.profile(trial.case, self.home)
        trial.space = joint.switch_space.enumerate_space(trial.case)
        trial.ref = [
            [
                dict(id=j, prompt_sha256=digest(["independent", j]), answer_sha256=digest([1, 2]))
                for j in range(16)
            ]
        ]
        trial.policy = dict(
            joint.defaults(trial.case, trial.profile),
            output_mode="natural",
            references=[digest(trial.ref[0])],
        )
        history = []
        for scale in (1.25, 1.05):
            step = trial.plan(history)["decision"]
            history.append(trial.simulate(step["request"], (scale,)))
        result = trial.plan(history)
        self.assertEqual(result["decision"]["method"], "two")
        self.assertTrue(all(not r["screening_pass"] for r in result["observations"]))
        self.assertTrue(all("predicted_margins" in r for r in result["decision"]["ranking"]))

    def test_static_source_is_not_a_critical_path(self):
        mapping = json.loads((ROOT / "examples/switch_attribution/compute.json").read_bytes())[
            "sources"
        ]
        model = ROOT / mapping[0]["path"]
        mapping[0]["path"] = "@model"
        native = self.data["primary"]["new_native"]
        source = diagnosis.sources(mapping, native, model)[0]
        self.assertIsNone(source["critical_fraction"])
        self.assertFalse(source["runtime_call_proven"])
        mapping[0]["shape"] = [1, 64]
        with self.assertRaisesRegex(ValueError, "signature mismatch"):
            diagnosis.sources(mapping, native, model)

    def test_clock_ambiguity_hash_drift_wrong_scope_and_missing_rows(self):
        for fault in (
            "clock",
            "pins",
            "activation",
            "warmup",
            "missing",
            "identity",
            "shape",
            "export",
        ):
            b = deepcopy(self.bundle)
            row = b["records"][0]
            x = row["export"]
            if fault == "clock":
                for anchor in x["clocks"][0]["anchors"]:
                    anchor["error_ns"] = 20
            if fault == "pins":
                x["files"][0]["sha256"] = digest("different")
            if fault == "activation":
                x["activation_sha256"] = digest("other")
            if fault == "warmup":
                b["records"][:2] = b["records"][:2][::-1]
            if fault == "missing":
                b["records"].pop()
            if fault == "identity":
                b["request"]["schedule"][0]["groups"].reverse()
            if fault == "shape":
                row["arm"]["groups"][0]["execution"]["ranks"][0]["steps"][0]["slots"][0][1] += 1
            if fault == "export":
                x["files"] = b["records"][1]["export"]["files"]
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                link.replay(b, self.home)

    def test_profile_budget_and_limits_precede_activation(self):
        req = self.bundle["request"]
        full = probe.request(
            self.plan, req["price"], limit_ns=10**17, overhead_ns=10**9, mode="all"
        )
        self.assertGreater(full["quoted_ns"], req["quoted_ns"])
        self.assertEqual(sum(len(x["groups"]) for x in full["schedule"]), 497)
        low = dict(req, limit_ns=req["quoted_ns"] - 1, fits=False)
        with self.assertRaisesRegex(ValueError, "budget"):
            probe.collect(low, self.home, self.fail, self.fail)
        with self.assertRaisesRegex(ValueError, "fully checked"):
            probe.collect(req, self.home, self.fail, self.fail)

    def test_instrumentation_cannot_pass_as_benchmark_even_if_relabelled(self):
        for flag in (dict(profiling=True), dict(instrumented=True), dict(mode="msprof")):
            arms = deepcopy(self.plan["arms"])
            arms["new_optimized"]["runtime"] = flag
            with self.assertRaisesRegex(ValueError, "instrumentation in benchmark"):
                probe.workload.plan(arms)
        sample = self.bundle["records"][0]["arm"]
        cell = self.bundle["request"]["schedule"][0]
        for purpose in ("msprof", "benchmark"):
            arm = dict(sample, measurement_purpose=purpose)
            with self.assertRaisesRegex(ValueError, "different measurement purpose"):
                link.metrics._run_arm(self.plan, cell, arm, arm["name"], {})
        wrong = deepcopy(self.bundle)
        wrong["records"][0]["arm"] = self.receipts[0]["batches"][0]["rounds"][0][0]
        with self.assertRaisesRegex(ValueError, "different measurement purpose"):
            link.replay(wrong, self.home)

    def test_collection_order_exports_and_increased_cost_stop(self):
        req = self.bundle["request"]
        rows = self.bundle["records"]
        exports = {row["arm"]["sample_sha256"]: row["export"] for row in rows}

        def export(sample, activation):
            self.assertEqual(exports[sample]["activation_sha256"], activation)
            return exports[sample]

        times = [r[k] for r in rows for k in ("started_ns", "released_ns")]
        audit = link.Replay(req, self.home)
        with (
            patch.object(probe, "time") as timer,
            patch.object(probe.capture, "_arm", side_effect=[r["arm"] for r in rows]) as capture,
        ):
            timer.perf_counter_ns.side_effect = times
            bundle, summary = probe._run(audit, self.fail, export, {}, 120)
            self.assertEqual(digest(bundle), digest(self.bundle))
            self.assertTrue(all(c.kwargs["purpose"] == "msprof" for c in capture.call_args_list))
            self.assertEqual(summary["charged_floor_ns"], self.data["charged_floor_ns"])
            self.assertFalse(summary["lease_verified"] or summary["performance_evidence"])
            self.assertEqual(
                [(c.args[1], c.args[2]) for c in capture.call_args_list],
                [(n, cell["groups"]) for cell, _, n in probe.sequence(req)],
            )
        exact = dict(req, limit_ns=req["quoted_ns"])
        audit = link.Replay(exact, self.home)
        with (
            patch.object(probe, "time") as timer,
            patch.object(probe.capture, "_arm", return_value=rows[0]["arm"]) as capture,
        ):
            timer.perf_counter_ns.side_effect = [times[0], req["quoted_ns"]]
            with self.assertRaisesRegex(ValueError, "remaining profiling budget"):
                probe._run(audit, self.fail, export, {}, 120)
            self.assertEqual(capture.call_count, 1)

    def test_reservation_must_share_native_control_even_without_case_checkpoint(self):
        profile = link.profile(self.case, self.home)
        case = deepcopy(self.case)
        case["price"] = dict(prefill_tps=10000, decode_tps=5000, setup_s=1, card_seconds=1000000)

        def run(plan):
            book = budget.book([dict(plan=plan, price=example_price(plan))])
            case[budget.PIN] = digest(book)
            return joint.rank.plan(
                case,
                joint.switch_space.enumerate_space(case),
                profile,
                joint.defaults(case, profile),
                rewrite_reserves=book,
            )

        self.assertIn("decision", run(self.plan))
        other = deepcopy(self.plan)
        p = other.pop("preflight")
        other["arms"]["new_native"]["runtime_sha256"] = digest("another runtime")
        other["preflight"] = prep._build(other, p["profiles"], p["tokens"], p["manifests"])
        with self.assertRaisesRegex(ValueError, "different reserved rewrite control"):
            run(other)

    def test_ambiguous_window_or_rank_disagreement_abstains(self):
        data = deepcopy(self.data)
        cell = data["sections"]["batches"][0]["arms"]["new_native"]
        cell["dominant"] = "unknown"
        result = diagnosis.planning(self.case, self.plan, data)
        self.assertEqual(result["dominant"], "unknown")
        self.assertIn("batch_disagreement", result["warnings"])
        self.assertEqual(
            diagnosis._leader(dict(compute_ns=60, comm_ns=30, dma_ns=10), 10), "unknown"
        )
        with self.assertRaisesRegex(ValueError, "synthetic case"):
            diagnosis.planning(dict(self.case, synthetic=False), self.plan, self.data)

    def test_offline_joint_reconstructs_raw_exports_and_refuses_service(self):
        case = self.root / "case.json"
        case.write_text(json.dumps(self.case), encoding="utf-8")
        out = self.root / "joint"
        report = self.root / "audit.json"
        args = ["plan", str(case), str(self.home)]
        req = self.bundle["request"]
        files = []
        for key in ("plan", "price"):
            file = self.root / (key + ".json")
            file.write_text(json.dumps(req[key]), encoding="utf-8")
            files.append(str(file))
        scheduled = self.root / "probe.json"
        with redirect_stdout(StringIO()):
            joint.main(
                [
                    "rewrite",
                    "profile-plan",
                    *files,
                    "--limit-ns",
                    str(req["limit_ns"]),
                    "--overhead-ns",
                    str(req["overhead_ns"]),
                    "--out",
                    str(scheduled),
                ]
            )
            self.assertEqual(digest(joint.load(scheduled)), digest(req))
            joint.main(["rewrite", "profile", str(self.home), "--out", str(report)])
            joint.main(args + ["--out", str(out)])
            joint.main(args + ["--replay", str(out)])
        self.assertEqual(json.loads(report.read_bytes())["bundle_sha256"], self.case[link.PIN])
        profile = joint.load(out / "profile.json")
        required = joint.load(out / "report.json")["fixed_batch_benchmark"]
        self.assertEqual(required["rows"], 357)
        self.assertEqual(required["required_receipts"], 4)
        self.assertFalse(required["validation_complete"] or required["timing_measured"])
        self.assertEqual(profile["dominant"], "compute")
        self.assertEqual(profile["features"]["gap"], 0)
        self.assertEqual(len(profile["width_context"]), 4)
        self.assertEqual(
            joint.load(out / "report.json")["operator"]["action"],
            "require_critical_path_and_source_map",
        )
        policy = joint.load(out / "policy.json")
        with self.assertRaisesRegex(ValueError, "offline diagnostic"):
            joint.evidence.validate_policy(self.case, profile, dict(policy, scope="service"))
        cfg = self.case["baseline"]
        other = dict(cfg, prefill_chunk=1024)
        left = joint.rank.encode(self.case, cfg, profile)
        right = joint.rank.encode(self.case, other, profile)
        self.assertNotEqual(left[-24:], right[-24:])
        with self.assertRaisesRegex(ValueError, "different rewrite profile model"):
            diagnosis.planning(dict(self.case, baseline=other), self.plan, self.data)
