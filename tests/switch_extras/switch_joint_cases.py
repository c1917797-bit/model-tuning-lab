"""Cross-component tests exercise real local code. All traces and timings are fixtures."""

from contextlib import contextmanager
from copy import deepcopy
from datetime import date
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_joint as joint
    import switch_joint_accounting as accounting
    import switch_joint_evidence as evidence
    import switch_joint_rank as rank
    import switch_memory
    import switch_profile
    import switch_space
    from switch_record import write_new
    from switch_trial import digest
    from skill_evolution import digest as file_digest
finally:
    sys.path.pop(0)


class Decisions(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        agents = self.root / ".agents"
        self.dest = agents / "experiments"
        self.dest.mkdir(parents=True)
        self.ledger = agents / "lesson-review.json"
        self.ledger.write_text("{}")
        (agents / "skills.registry.yaml").write_text("skills: [{id: skill, status: stable}]")
        self.case = joint.load(joint.CONFIG)
        self.case["workloads"] = [
            dict(input_tokens=q, output_tokens=d, batch=b, weight=w)
            for q, d, b, w in ((4096, 16, 1, 0.6), (512, 256, 3, 0.4))
        ]
        self.ref = [
            [
                dict(id=j, prompt_sha256=digest([i, j]), answer_sha256=digest([1, 2]))
                for j in range(w["batch"])
            ]
            for i, w in enumerate(self.case["workloads"])
        ]
        self.space = switch_space.enumerate_space(self.case)
        self.profile = switch_profile.analyze(joint.EXAMPLES / "communication", expected_ranks=4)
        self.policy = joint.defaults(self.case, self.profile)
        self.policy["output_mode"] = "natural"
        self.policy["references"] = list(map(digest, self.ref))

    def plan(self, obs=()):
        return rank.plan(self.case, self.space, self.profile, self.policy, obs, root=self.root)

    def simulate(self, req, scales=(0.5, 0.5)):
        cells = []
        for i, w in enumerate(self.case["workloads"]):
            pairs = []
            for j in range(4):
                pair = []
                for arm in ("control", req["candidate"]):
                    cfg = req["control"] if arm == "control" else req["treatment"]
                    sid = digest([i, j, req["candidate"], arm])
                    scale = 1 if arm == "control" else scales[i]
                    rows = [
                        dict(
                            **r,
                            input_tokens=w["input_tokens"],
                            tokens=2,
                            finish="stop",
                            first_ms=2 * scale,
                            last_ms=4 * scale,
                            end_ms=6 * scale,
                        )
                        for r in self.ref[i]
                    ]
                    pair.append(
                        dict(
                            arm=arm,
                            requests=rows,
                            released=True,
                            activation=cfg,
                            sample_id=sid,
                            rank_proofs={str(k): digest([sid, k]) for k in range(4)},
                            runtime_sha256=self.policy["runtime_sha256"],
                        )
                    )
                pairs.append(pair[::-1] if j % 2 else pair)
            cells.append(dict(workload_sha256=digest(w), pairs=pairs, reference=self.ref[i]))
        return dict(
            scope=self.policy["scope"],
            protocol=evidence.PROTOCOL,
            request_sha256=digest(req),
            candidate=req["candidate"],
            cells=cells,
        )

    def test_task_cost_files_match_authenticated_protocol_only(self):
        private = self.root / "cost"
        with self.assertRaises(ValueError):
            accounting.export_inputs(private, None, self.policy, self.plan(), [])
        self.assertFalse(private.exists())
        self.profile["synthetic"] = False
        self.policy["runtime_sha256"] = digest("local service contract runtime")
        entry = dict(
            action="profile_and_tune",
            diagnostic_only=False,
            selected=[dict(name="shared", mode="reuse")],
            runtime_sha256=self.policy["runtime_sha256"],
            admission_sha256=digest("admission"),
            baseline_sha256=digest("review"),
        )
        self.policy.update(
            scope="service",
            attestation_sha256=digest("external fixture"),
            transition_sha256=digest([entry["admission_sha256"], entry["baseline_sha256"]]),
            implementation_sha256=digest([entry["selected"], None]),
        )
        initial = self.plan()
        accounting.export_inputs(private, entry, self.policy, initial, [])
        req = initial["decision"]["request"]
        receipt = self.simulate(req)
        final = self.plan([receipt])
        post = self.root / "closed"
        accounting.export_inputs(post, entry, self.policy, final, [receipt])
        proposal = evidence.proposal(
            self.case, self.policy, self.profile, req, final["observations"][0]
        )
        self.assertEqual(
            file_digest(private / "implementation.json"),
            proposal["protocol"]["implementation_sha256"],
        )
        self.assertEqual(
            file_digest(private / "request-0.json"), proposal["protocol"]["request_sha256"]
        )
        self.assertEqual(
            file_digest(post / "evidence-0.json"), proposal["results"]["content_sha256"]
        )
        altered = self.root / "bad"
        with self.assertRaisesRegex(ValueError, "changed cost receipt"):
            accounting.export_inputs(altered, entry, self.policy, final, [dict(receipt, cells=[])])
        self.assertFalse(altered.exists())

    def test_budget_replan_hard_gate_and_no_training_on_synthetic(self):
        history = []
        for i, method in enumerate(["profile_seed", "profile_seed", "two", "one"]):
            decision = self.plan(history)["decision"]
            self.assertEqual(decision["method"], method)
            self.assertEqual(decision["remaining"], 4 - i)
            history.append(self.simulate(decision["request"], (0.5 + i / 8, 0.6 + i / 5)))
        result = self.plan(history)
        self.assertEqual(result["decision"]["action"], "budget_review")
        self.assertEqual(len(set(r["candidate"] for r in result["observations"])), 4)
        self.assertEqual(result["best_screened"], history[0]["candidate"])
        with self.assertRaisesRegex(ValueError, "budget"):
            self.plan(history + [history[0]])
        with self.assertRaises(ValueError):
            evidence.proposal(
                self.case,
                self.policy,
                self.profile,
                result["requests"][0],
                result["observations"][0],
            )
        history[0]["cells"][1]["pairs"][1][0]["requests"][0]["answer_sha256"] = digest("wrong")
        self.assertEqual(self.plan(history[:1])["decision"]["action"], "quality_review")
        with self.assertRaisesRegex(ValueError, "no further trial"):
            self.plan(history)

    def test_long_request_regression_not_hidden_by_weighted_gain(self):
        request = self.plan()["decision"]["request"]
        rec = self.simulate(request, (0.25, 1.2))
        result = self.plan([rec])
        row = result["observations"][0]
        self.assertGreater(row["gain"], 0)
        self.assertLess(min(row["margins"]), 0)
        self.assertFalse(row["screening_pass"])
        self.assertIsNone(result["best_screened"])

    def test_absolute_targets_survive_screening_even_when_control_is_slow(self):
        goals = [
            dict(workload_sha256=digest(w), max_ttft_ms=1.0, max_tpot_ms=5, min_throughput_tps=100)
            for w in self.case["workloads"]
        ]
        req = self.plan()["decision"]["request"]
        target = evidence.memory_target(self.case, self.policy, self.profile, req["treatment"])
        self.case["baseline_goals"] = goals
        self.policy["case_sha256"] = digest(self.case)
        req = self.plan()["decision"]["request"]
        result = self.plan([self.simulate(req, scales=(0.9, 0.9))])
        row = result["observations"][0]
        self.assertFalse(row["screening_pass"])
        self.assertTrue(row["relative_pass"])
        self.assertFalse(row["absolute_pass"])
        self.assertAlmostEqual(row["margins"][0], -0.8)
        self.assertAlmostEqual(row["cells"][0]["missed_goals"][0]["gap"], 0.8)
        self.assertIsNone(result["best_screened"])
        self.assertNotEqual(
            target, evidence.memory_target(self.case, self.policy, self.profile, req["treatment"])
        )
        good = self.plan([self.simulate(req, scales=(0.5, 0.5))])
        self.assertEqual(good["best_screened"], req["candidate"])
        goals[1]["workload_sha256"] = goals[0]["workload_sha256"]
        self.policy["case_sha256"] = digest(self.case)
        with self.assertRaisesRegex(ValueError, "goal"):
            self.plan()

    def test_joint_feedback_updates_the_transfer_distribution_once(self):
        import switch_joint_transfer_cases as cases

        t = cases.TransferTests()
        t.setUp()
        self.addCleanup(t.doCleanups)
        self.profile["synthetic"] = False
        self.policy.update(
            scope="service",
            runtime_sha256=digest("local service contract runtime"),
            attestation_sha256=digest("unit"),
            allow_transfer=True,
        )
        t.policy, t.profile, t.case = self.policy, self.profile, self.case
        self.root = t.root
        t.cfg = self.plan()["decision"]["request"]["treatment"]
        key = t.insert()
        d = self.plan()["decision"]
        hint = d["ranking"][0]["transfer"]
        rec = self.simulate(d["request"])
        row = self.plan([rec])["observations"][0]
        fit = row["calibration"]
        self.assertEqual(fit["prior"], hint["posterior"])
        self.assertEqual(fit["sources"], [key])
        v, n = hint["sd"] ** 2, self.policy["noise"] ** 2
        self.assertAlmostEqual(
            fit["posterior"], (n * hint["posterior"] + v * row["gain"]) / (v + n)
        )
        self.assertAlmostEqual(fit["sd"] ** 2, v * n / (v + n))
        self.assertEqual(fit, self.plan([rec])["observations"][0]["calibration"])
        rec["cells"][1]["pairs"][1][0]["requests"][0]["answer_sha256"] = digest("wrong")
        fail = self.plan([rec])["observations"][0]["calibration"]
        self.assertEqual(fail["route"], "avoid")
        self.assertNotIn("posterior", fail)
        # A newly reviewed prior may leave the configuration unchanged. It
        # still cannot be used to reinterpret the already issued request.
        t.insert(2)
        self.assertEqual(self.plan()["decision"]["request"]["candidate"], d["request"]["candidate"])
        with self.assertRaisesRegex(ValueError, "contract drift"):
            self.plan([rec])

    def test_change_in_warmup_breaks_next_receipt_chain_even_if_medians_match(self):
        first = self.simulate(self.plan()["decision"]["request"])
        initial = self.plan([first])
        second = self.simulate(initial["decision"]["request"])
        first["cells"][0]["pairs"][0][0]["requests"][0]["first_ms"] += 0.1
        changed = self.plan([first])
        a, b = (r["observations"][0] for r in (initial, changed))
        self.assertEqual(a["gain"], b["gain"])
        self.assertEqual(a["evidence"], b["evidence"])
        self.assertNotEqual(a["content_sha256"], b["content_sha256"])
        with self.assertRaisesRegex(ValueError, "contract drift"):
            self.plan([first, second])

    def test_drift_missing_rank_scope_and_duplicate_measurement(self):
        request = self.plan()["decision"]["request"]
        for mutation in ("duplicate", "rank", "activation", "scope", "cohort", "release", "length"):
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                rec = self.simulate(request)
                b = rec["cells"][0]["pairs"][0][0]
                if mutation == "rank":
                    b["rank_proofs"].pop("1")
                if mutation == "duplicate":
                    b["rank_proofs"]["2"] = rec["cells"][1]["pairs"][0][0]["rank_proofs"]["0"]
                if mutation == "activation":
                    b["activation"] = dict(b["activation"], dp=9)
                if mutation == "scope":
                    rec["scope"] = "service"
                if mutation == "cohort":
                    rec["cells"].pop()
                if mutation == "release":
                    b["released"] = False
                if mutation == "length":
                    b["requests"][0]["input_tokens"] -= 1
                self.plan([rec])
        self.profile["dominant"] = "unknown"
        self.assertEqual(self.plan()["decision"]["action"], "profile_review")

    def test_capture_callback_activation_and_budget(self):
        self._activation_round()

    def test_explicit_disabled_prefill_survives_reprofile_and_rebase(self):
        self.case["chunked_prefill"] = False
        self.space = switch_space.enumerate_space(self.case)
        self._activation_round()

    def _activation_round(self):
        # Local workloads differ from the historical archive. Also replay via the public CLI.
        self.case["evidence"] = {}
        self.policy["case_sha256"] = digest(self.case)
        request = self.plan()["decision"]["request"]
        seen = []
        arms = {}

        @contextmanager
        def activate(arm, cfg, sid):
            self.assertIs(cfg.get("chunked_prefill"), self.case.get("chunked_prefill"))
            arms[sid] = arm
            proof = dict(
                activation=cfg,
                sample_id=sid,
                runtime_sha256=self.policy["runtime_sha256"],
                rank_proofs={str(k): digest([sid, k]) for k in range(4)},
            )
            try:
                yield proof
            finally:
                proof.update(released=True)
                seen.append(arm)

        def stream(i, key, sid, deadline, stop):
            yield dict(token_id=1)
            time.sleep(0.001)
            yield dict(token_id=2)
            yield dict(
                id=key,
                sample_id=sid,
                finish="stop",
                input_tokens=self.case["workloads"][i]["input_tokens"],
                prompt_sha256=self.ref[i][key]["prompt_sha256"],
            )

        with self.assertRaisesRegex(ValueError, "budget"):
            evidence.collect(
                self.case,
                self.policy,
                request,
                self.ref,
                activate,
                stream,
                profile=self.profile,
                root=self.root,
                max_requests=31,
            )
        forged = deepcopy(request)
        forged["treatment"]["tp"] = 32
        forged["candidate"] = digest(forged["treatment"])
        with self.assertRaisesRegex(ValueError, "not the scheduled"):
            evidence.collect(
                self.case,
                self.policy,
                forged,
                self.ref,
                activate,
                stream,
                profile=self.profile,
                root=self.root,
            )
        self.assertEqual(seen, [])
        rec = evidence.collect(
            self.case,
            self.policy,
            request,
            self.ref,
            activate,
            stream,
            profile=self.profile,
            root=self.root,
            max_requests=32,
        )
        self.assertEqual(len(seen), 16)
        self.assertEqual(self.plan([rec])["decision"]["remaining"], 3)

        def step(run, phase, index):
            return [
                dict(
                    run_id=run,
                    phase=phase,
                    rank=r,
                    device=0,
                    step=index,
                    tokens=16,
                    start_ns=start,
                    end_ns=start + 10000,
                )
                for r in range(4)
                for start in [r * 100000 + index * 10000]
            ]

        @contextmanager
        def capture(raw, run, count):
            yield
            task = "AllReduce,HCCL" if run == "base" else "MatMul,AI_CORE"
            for r in range(count):
                folder = raw / f"rank-{r}"
                folder.mkdir()
                lines = ["Device,Name,Type,Start(ns),End(ns),synthetic"]
                for i in range(1, 4):
                    start = r * 100000 + i * 10000
                    # Here only Prefill changes family. Decode must not mask this shift.
                    name = "AllReduce,HCCL" if run == "short_prompt" and i > 1 else task
                    lines.append(f"0,{name},{start},{start + 8000},true")
                (folder / "kernel_details.csv").write_text("\n".join(lines))

        @contextmanager
        def profile_activation(cfg):
            self.assertIs(cfg.get("chunked_prefill"), self.case.get("chunked_prefill"))
            proof = dict(
                identity_sha256=self.policy["runtime_sha256"], treatment_sha256=digest(cfg)
            )
            try:
                yield proof
            finally:
                proof.update(released=True)
                seen.append("profile")

        base = self.root / "base"
        self.profile = joint.switch_reprofile.collect(
            base,
            run_id="base",
            identity_sha256=self.policy["runtime_sha256"],
            treatment_sha256=digest(joint.activation_settings(self.case, self.case["baseline"])),
            expected_ranks=4,
            capture=capture,
            step=step,
            warmup=1,
            prefill=1,
            decode=2,
        )["profile"]
        self.policy.update(profile_sha256=self.profile["evidence_sha256"])
        # Exercise the actual callbacks and rollback. Use a deterministic
        # synthetic clock for the two arms when testing the positive rebase.
        capture_batch = evidence._batch

        def fixed_batch(stream, sid, *args):
            rows = capture_batch(stream, sid, *args)
            scale = 2 if arms[sid] == "control" else 1
            for row in rows:
                row.update(first_ms=scale, last_ms=2 * scale, end_ms=3 * scale)
            return rows

        @patch.object(evidence, "_batch", fixed_batch)
        def run_trial(folder, run_id="after", activation=profile_activation, **options):
            return joint.trial(
                self.case,
                self.policy,
                self.profile,
                base,
                self.root / folder,
                history=[],
                references=self.ref,
                activate=activate,
                stream=stream,
                profile_step=step,
                profile_capture=capture,
                profile_activation=activation,
                run_id=run_id,
                root=self.root,
                max_requests=32,
                **options,
            )

        trial = run_trial("try")
        self.assertTrue(trial["comparison"]["shifted"])
        self.assertEqual(trial["decision"]["remaining"], 3)
        self.assertEqual(seen[-1], "profile")
        saved = joint.load(self.root / "try" / "paired.json")
        self.assertEqual(self.plan([saved])["observations"], trial["observations"])
        nxt = trial["next_preview"]
        self.assertEqual(nxt["scope"], "offline")
        self.assertEqual(nxt["observations"], [])
        self.assertEqual(nxt["decision"]["remaining"], 3)
        self.assertEqual(nxt["decision"]["request"]["control"], trial["requests"][-1]["treatment"])
        self.assertIs(
            nxt["decision"]["request"].get("chunked_prefill"), self.case.get("chunked_prefill")
        )
        if "chunked_prefill" in self.case:
            self.assertEqual(
                trial["comparison"]["after_treatment_sha256"],
                digest(dict(request["treatment"], chunked_prefill=False)),
            )
            return
        follow = joint.load(self.root / "try" / "next-policy.json")
        self.assertEqual(follow["profile_sha256"], saved["after_profile_sha256"])
        self.assertNotEqual(follow["profile_sha256"], self.policy["profile_sha256"])
        self.assertEqual(nxt["dominant"], "compute")
        self.policy["output_mode"] = "exact"
        with self.assertRaisesRegex(ValueError, "shorter than requested"):
            run_trial("short")
        self.assertFalse((self.root / "short" / "after").exists())
        self.assertEqual(seen.count("profile"), 1)

        self.policy["output_mode"] = "natural"
        with self.assertRaisesRegex(ValueError, "phase"):
            run_trial("wrong", phase="mixed")
        self.assertFalse((self.root / "wrong").exists())

        @contextmanager
        def drift(cfg):
            with profile_activation(cfg) as proof:
                yield proof
            proof["treatment_sha256"] = digest("wrong at release")

        with self.assertRaisesRegex(ValueError, "release"):
            run_trial("release", activation=drift)
        self.assertFalse((self.root / "release" / "paired.json").exists())

        def events(folder, kind):
            profile = joint.switch_reprofile._read(folder)["profile"]
            path = folder / "events.json"
            joint.save(
                path,
                {
                    "schema": "switch-events/v1",
                    "clock": "correlated_ns",
                    "synthetic": True,
                    "profile_sha256": profile["evidence_sha256"],
                    "span_ns": 30000,
                    "events": [dict(id="host", deps=[], kind=kind, start_ns=0, end_ns=26000)],
                },
            )
            return path

        original = events(base, "launch")
        data = joint.switch_attribution.attribute(self.profile, original)
        self.profile.update(
            attribution=data, device_dominant=self.profile["dominant"], dominant=data["dominant"]
        )
        self.policy["attribution_sha256"] = data["evidence_sha256"]

        def post(folder):
            self.assertEqual(seen[-1], "profile")
            return events(folder, "queue")

        with self.assertRaisesRegex(ValueError, "event reader"):
            run_trial("missing")
        self.assertFalse((self.root / "missing").exists())
        result = run_trial("phase", "short_prompt", phase="prefill", after_events=post)
        delta = result["comparison"]
        self.assertEqual(delta["target"], "prefill")
        self.assertTrue(delta["shifted"])
        self.assertFalse(delta["phases"]["decode"]["shifted"])
        self.assertEqual(result["next_preview"]["dominant"], "queue")
        dest = self.root / "phase"
        saved = joint.load(dest / "paired.json")
        revised = joint.load(dest / "next-policy.json")
        self.assertNotEqual(revised["attribution_sha256"], self.policy["attribution_sha256"])
        self.assertEqual(revised["attribution_sha256"], saved["after_attribution_sha256"])
        self.assertEqual(saved["reprofile_phase"], "prefill")
        self.assertEqual(revised["budget"], 3)
        self.assertEqual(revised["scope"], "offline")
        raw = joint.switch_reprofile._read(dest / "after")["profile"]
        replay = dict(attributed=True, events=dest / "after" / "events.json")
        self.assertEqual(
            joint._paired_profile(raw, saved, "prefill", **replay), joint.load(dest / "after.json")
        )
        with self.assertRaisesRegex(ValueError, "phase"):
            joint._paired_profile(raw, saved, "decode", **replay)
        for key in ("reprofile_phase", "after_attribution_sha256"):
            incomplete = dict(saved)
            del incomplete[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "phase|attribution"):
                joint._paired_profile(raw, incomplete, "prefill", **replay)
        with self.assertRaisesRegex(ValueError, "different post-treatment attribution"):
            joint._paired_profile(
                raw, dict(saved, after_attribution_sha256=digest("stale")), "prefill", **replay
            )
        with self.assertRaisesRegex(ValueError, "need comparable"):
            joint._paired_profile(raw, saved, "prefill", attributed=True)
        joint.save(dest / "case.json", self.case)
        joint.save(dest / "policy.json", self.policy)
        for mode in ("--out", "--replay"):
            result = subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "scripts/switch_loop.py",
                    "joint",
                    "plan",
                    dest / "case.json",
                    base,
                    "--policy",
                    dest / "policy.json",
                    "--events",
                    original,
                    "--receipt",
                    dest / "paired.json",
                    "--after",
                    dest / "after",
                    "--after-events",
                    replay["events"],
                    "--phase",
                    "prefill",
                    mode,
                    self.root / "public",
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(joint.load(self.root / "public" / "next-policy.json"), revised)
            report = joint.load(self.root / "public" / "report.json")
            self.assertEqual(report["after"]["phase_compare"], delta)
        with self.assertRaisesRegex(ValueError, "wrong capture"):
            run_trial("stale", after_events=lambda folder: original)
        self.assertFalse((self.root / "stale" / "next-preview.json").exists())

    def test_exact_lengths_and_canonical_identity(self):
        self.policy["output_mode"] = "exact"
        request = self.plan()["decision"]["request"]
        rec = self.simulate(request)
        result = self.plan([rec])
        self.assertIn("short_output", result["observations"][0]["hard_failures"])
        self.assertEqual(result["decision"]["action"], "quality_review")
        rec["after_profile_sha256"] = digest("unrelated annotation")
        self.assertEqual(result, self.plan([rec]))
        args = self.policy, self.profile, request["treatment"]
        new = deepcopy(self.case)
        new["model"]["weight_index_sha256"] = digest("different weights")
        self.assertNotEqual(
            evidence.memory_target(self.case, *args), evidence.memory_target(new, *args)
        )

    def test_profile_shape_and_rank_consensus(self):
        other = switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)
        self.assertEqual(joint.contrast(self.profile, other)["current"], "compute")
        with self.assertRaises(ValueError):
            joint.contrast(self.profile, self.profile)
        other["hotspots"][0]["shape"] = [99, 64]
        op = joint.operator(
            self.root, other, joint.DEMO / "modeling.py", joint.DEMO / "catalog.json"
        )
        self.assertEqual(op["action"], "review_graph_or_layout")
        self.assertFalse((self.root / "operator-0").exists())

    def test_follow_up_rebases_only_a_linked_screen_with_unspent_budget(self):
        after = switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)
        # Fixtures use different workloads from the archive template, so drop its pointer.
        case = dict(self.case, evidence={})
        policy = dict(
            self.policy, case_sha256=digest(case), throughput_ratio=1.2, noise=0.25, cost=0.01
        )
        req = rank.plan(case, self.space, self.profile, policy)["decision"]["request"]
        record = dict(self.simulate(req), after_profile_sha256=after["evidence_sha256"])
        for key, obj in (("case", case), ("policy", policy), ("receipt", record)):
            joint.save(self.root / key, obj)

        def replay(dest):
            return subprocess.run(
                [
                    sys.executable,
                    "-X",
                    "utf8",
                    "-B",
                    "scripts/switch_loop.py",
                    "joint",
                    "plan",
                    self.root / "case",
                    joint.EXAMPLES / "communication",
                    "--policy",
                    self.root / "policy",
                    "--receipt",
                    self.root / "receipt",
                    "--after",
                    joint.EXAMPLES / "compute",
                    "--out",
                    dest,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                timeout=60,
            )

        dest = self.root / "out"
        result = replay(dest)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(joint.load(dest / "next-case.json")["baseline"], req["treatment"])
        preview = joint.load(dest / "next-preview.json")
        advisory = joint.load(dest / "next-policy.json")
        self.assertEqual(advisory["scope"], "offline")
        for key in ("throughput_ratio", "noise", "cost"):
            self.assertEqual(advisory[key], policy[key])
        self.assertEqual(preview["observations"], [])
        self.assertEqual(preview["decision"]["remaining"], 3)
        report = joint.load(dest / "report.json")
        self.assertFalse(report["after"]["causal_gain_proven"])
        self.assertEqual(report["after"]["next_step"], "rebaseline_and_replan")
        self.assertEqual(report["best_review_candidate"], req["candidate"])
        # A smaller, still over-threshold effect at this noise level warrants
        # inspecting the paired trace but cannot become the new denominator.
        weaker = dict(
            self.simulate(req, (0.75, 0.75)), after_profile_sha256=after["evidence_sha256"]
        )
        (self.root / "receipt").write_text(json.dumps(weaker))
        review = self.root / "review"
        checked = replay(review)
        self.assertEqual(checked.returncode, 0, checked.stderr)
        report = joint.load(review / "report.json")
        self.assertEqual(report["best_screened"], req["candidate"])
        self.assertIsNone(report["best_review_candidate"])
        self.assertEqual(report["after"]["next_step"], "review_profile")
        self.assertNotIn("new_control", report["after"])
        self.assertFalse(list(review.glob("next-*.json")))
        record["after_profile_sha256"] = digest("unpaired")
        (self.root / "receipt").write_text(json.dumps(record))
        self.assertIn("unbound after profile", replay(self.root / "wrong").stderr)

    def test_arrival_mix_and_card_seconds(self):
        case = self.case
        case["traffic"] = [
            dict(
                workload_sha256=digest(w),
                concurrency=n,
                arrivals_ms=list(range(n)),
                cache_hit_rate=0.85,
            )
            for n, w in zip((6, 16), case["workloads"])
        ]
        case["batch_timeout_ms"] = 5
        cfg = dict(case["baseline"], prefix_cache=1)
        vector = rank.encode(case, cfg, self.profile)
        self.assertNotEqual(vector, rank.encode(dict(case, traffic=None), cfg, self.profile))
        demand = joint.switch_traffic.demand(case, cfg)
        self.assertEqual(demand[0]["queue_p95_ms"], 5)
        case["price"] = dict(prefill_tps=1000, decode_tps=250, setup_s=1, card_seconds=1)
        self.policy.update(case_sha256=digest(case))
        self.assertEqual(self.plan()["decision"]["action"], "budget_review")
        case["price"]["card_seconds"] = 100000
        self.policy.update(case_sha256=digest(case))
        decision = self.plan()["decision"]
        row = decision["ranking"][0]
        self.assertGreater(row["card_seconds"], 0)
        with self.assertRaisesRegex(ValueError, "contract drift"):
            self.plan([self.simulate(decision["request"])])
        case["traffic"][0]["cache_hit_rate"] = 2
        with self.assertRaises(ValueError):
            rank.encode(case, cfg, self.profile)

    def test_ceiling_follows_next_critical_branch(self):
        raw = switch_profile.analyze(joint.EXAMPLES / "compute", expected_ranks=4)
        raw["attribution"] = joint.switch_attribution.attribute(raw, joint.switch_attribution.DEMO)
        bound = joint.defaults(self.case, raw)
        evidence.validate_policy(self.case, raw, bound)
        with self.assertRaisesRegex(ValueError, "attribution"):
            evidence.validate_policy(
                self.case, raw, dict(bound, attribution_sha256=digest("wrong"))
            )
        result = joint.switch_traffic.opportunity(raw, dict(wall_speedup_goal=2))
        self.assertTrue(result["cannot_reach"])
        self.assertAlmostEqual(result["exposed"], 0.625)
        self.assertAlmostEqual(result["removable_upper"], 0.43)
        self.assertLess(result["ceiling"], 2)
        self.assertFalse(joint.switch_traffic.opportunity(self.profile, {})["known"])

    def test_reviewed_layout_feedback_and_workload_isolation(self):
        # Exercise the external protocol inside the private temporary ledger only.
        self.policy.update(
            scope="service",
            runtime_sha256=digest("local service contract runtime"),
            attestation_sha256=digest("test-independent-binding"),
        )
        with self.assertRaisesRegex(ValueError, "non-fixture"):
            self.plan()
        self.profile["synthetic"] = False
        request = self.plan()["decision"]["request"]
        rec = self.simulate(request, (1.3, 1.3))
        row = self.plan([rec])["observations"][0]
        item = evidence.proposal(self.case, self.policy, self.profile, request, row)
        ident = "exp-" + date.today().strftime("%Y%m%d") + "-layout"
        write_new(item, ident, self.dest)
        self.assertEqual(self.plan()["decision"]["request"], request)
        self.ledger.write_text(
            json.dumps(
                {
                    ident: dict(
                        state="adopted",
                        review_by="2099-12-01",
                        skills=["skill"],
                        reason="test",
                        sha256=file_digest(self.dest / (ident + ".yaml")),
                    )
                }
            )
        )
        decision = self.plan()["decision"]
        self.assertIn(request["candidate"], decision["held"])
        self.assertNotEqual(decision["request"]["candidate"], request["candidate"])
        self.policy["references"][0] = digest("different-input")
        self.assertNotIn(request["candidate"], self.plan()["decision"]["held"])
        self.assertEqual(len(switch_memory.inventory(self.root)), 1)


class Integration(unittest.TestCase):
    def test_compute_vs_communication_and_replay(self):
        def cli(trace, *args):
            return subprocess.run(
                [
                    sys.executable,
                    "-B",
                    "-X",
                    "utf8",
                    "scripts/switch_loop.py",
                    "joint",
                    "demo",
                    "--trace",
                    trace,
                    *args,
                ],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
            )

        with tempfile.TemporaryDirectory() as work:
            for trace in ("communication", "compute"):
                dest = Path(work) / trace
                result = cli(trace, "--out", dest)
                self.assertEqual(result.returncode, 0, result.stderr)
                report = joint.load(dest / "report.json")
                cfg = report["next_request"]["treatment"]
                self.assertFalse(report["deployment_permitted"])
                self.assertGreater(report["shards"]["checked"], 0)
                self.assertIn("ascend-cannbot-profiler", report["skills"])
                self.assertIn("runtime-monkeypatch-delivery", report["skills"])
                if trace == "communication":
                    self.assertEqual((cfg["tp"], cfg["dp"]), (2, 2))
                    self.assertNotIn("operator_sha256", cfg)
                    self.assertFalse((dest / "delivery").exists())
                else:
                    patch = report["operator"]["patch"]
                    self.assertTrue(patch["activated"] and patch["rollback"])
                    self.assertEqual(cfg["operator_sha256"], patch["archive_sha256"])
                    self.assertTrue((dest / "delivery" / patch["archive"]).is_file())
                replay = cli(trace, "--replay", dest)
                self.assertEqual(replay.returncode, 0, replay.stderr)
                (dest / "decision.json").write_text("{}")
                failure = cli(trace, "--replay", dest)
                self.assertNotEqual(failure.returncode, 0)
                self.assertIn("changed saved evidence", failure.stderr)


if __name__ == "__main__":
    unittest.main()
