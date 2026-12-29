"""Synthetic contracts in private temp dirs. No sockets or device runtimes."""

from copy import deepcopy
from datetime import date
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_capture  # noqa: F401 - lazy import after the temporary path is removed
    import switch_tuning as tune
    import switch_memory as mem
    import switch_p0 as p0
    import skill_evolution
    from switch_trial import digest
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
        self.ref = [
            dict(id=i, prompt_sha256=digest(i), answer_sha256=digest([1, 2])) for i in range(16)
        ]
        self.case = p0.load(ROOT / "configs/switch_p0_cpu.json")
        self.case.update(
            protocol="paired-stream-v1",
            dataset_sha256=digest(self.ref),
            runtime_sha256=digest("runtime-1"),
            repeats=3,
        )
        self.case["target"].update(
            soc="Ascend910B4",
            tp=4,
            dtype="BF16",
            model="model-x",
            workload="test-requests",
            framework="test-1",
        )

    def record(self, name, scale=0.6):
        rounds = []
        for i in range(4):
            pair = []
            for arm in ("control", name) if i % 2 == 0 else (name, "control"):
                cfg = self.case["baseline"] if arm == "control" else self.case["candidates"][arm]
                speed = 1 if arm == "control" else scale
                rows = [
                    dict(
                        **r,
                        input_tokens=32,
                        tokens=2,
                        finish="stop",
                        first_ms=2 * speed,
                        last_ms=4 * speed,
                        end_ms=5 * speed,
                    )
                    for r in self.ref
                ]
                pair.append(
                    dict(
                        arm=arm,
                        activation=cfg,
                        settings_sha256=digest(cfg),
                        proof_sha256=digest([name, arm, i, "proof"]),
                        requests=rows,
                        runtime_sha256=self.case["runtime_sha256"],
                        sample_id=digest([name, arm, i]),
                    )
                )
            rounds.append(pair)
        return dict(
            capture="common-clock-token-stream/v1",
            reference=self.ref,
            candidate=name,
            rounds=rounds,
            case_sha256=digest(self.case),
        )

    def test_from_cold_to_learning_and_review(self):
        records = []
        methods = []
        for i in range(4):
            proposal = tune.plan(self.case, records, root=self.root)
            methods.append(proposal["method"])
            if i >= 2:
                # All exact matches stay a hard gate, not a random fourth Gaussian.
                self.assertEqual(proposal["ranking"][0]["learned_metrics"], list(tune.METRICS[:3]))
            records.append(self.record(proposal["selected"], 0.7 if i % 2 == 0 else 1.1))
        self.assertEqual(methods, ["cold_start", "cold_start", "two_step", "one_step"])
        done = tune.plan(self.case, records, root=self.root)
        self.assertFalse(done["deployment_permitted"])
        self.assertEqual(done["next_action"], "budget_review")
        self.assertEqual(done["observations"][1]["calibration"]["route"], "review")

    def register(self, rec, accepted):
        item = p0.intake(self.case, rec, digest(["raw", rec]))
        if accepted:
            self.assertEqual(item["decision"], "inconclusive")
            item["decision"] = "accepted"
        key = "exp-" + date.today().strftime("%Y%m%d") + "-" + rec["candidate"]
        p0.write_new(item, key, self.dest)
        ledger = p0.load(self.ledger)
        self.assertEqual(mem.inventory(self.root)[-1]["samples"], [])
        ledger[key] = dict(
            state="adopted",
            review_by="2099-12-01",
            skills=["skill"],
            reason="unit",
            sha256=skill_evolution.digest(self.dest / (key + ".yaml")),
        )
        self.ledger.write_text(json.dumps(ledger))

    def test_receipt_reenters_next_task_only_after_review(self):
        initial = tune.plan(self.case, [], root=self.root)
        self.assertEqual(initial["selected"], "chunk")
        rec = self.record("graph")
        self.register(rec, True)
        reranked = tune.plan(self.case, [], root=self.root)
        self.assertEqual(reranked["selected"], "graph")
        self.assertEqual(reranked["ranking"][0]["memory"]["route"], "probe")
        with self.assertRaisesRegex(ValueError, "already in historical"):
            tune.plan(self.case, [rec], root=self.root)
        self.assertEqual(
            tune.plan(self.case, [], before=date.today().isoformat(), root=self.root)["selected"],
            "chunk",
        )
        self.case["dataset_sha256"] = digest("different queries")
        self.assertEqual(tune.plan(self.case, [], root=self.root)["selected"], "chunk")

    def test_rejection_overrides_exploration(self):
        rec = self.record("chunk", 1.3)
        self.register(rec, False)
        next_plan = tune.plan(self.case, [], root=self.root)
        self.assertIn("chunk", next_plan["held"])
        self.assertNotEqual("chunk", next_plan["selected"])

    def test_cannot_launder_invalid_measurements(self):
        rec = self.record("graph")
        for field in ("runtime_sha256", "proof_sha256", "settings_sha256"):
            bad = deepcopy(rec)
            bad["rounds"][0][0][field] = "0" * 64
            with self.assertRaises(ValueError):
                tune.plan(self.case, [bad], root=self.root)
        bad = deepcopy(rec)
        bad["rounds"][0][0]["requests"][0]["answer_sha256"] = "0" * 64
        result = tune.plan(self.case, [bad], root=self.root)
        self.assertEqual(result["next_action"], "quality_review")
        self.assertEqual(result["observations"][0]["calibration"]["route"], "avoid")
        with self.assertRaises(ValueError):
            p0.intake(dict(self.case, protocol="cpu-reference-v1"), rec, digest(rec))
        self.case["allow_mtp"] = False
        with self.assertRaisesRegex(ValueError, "MTP"):
            tune.plan(self.case, [], root=self.root)

    def test_queue_bound_and_repeated_proof(self):
        report = tune.queue_bound([0, 2, 4, 50, 53], 3, 5)
        self.assertEqual(report["sizes"], [3, 2])
        self.assertEqual(report["p95_wait_ms"], 5)
        with self.assertRaises(ValueError):
            tune.queue_bound([1, 0], 3, 5)
        a, b = self.record("graph"), self.record("chunk")
        b["rounds"][0][0]["proof_sha256"] = a["rounds"][0][0]["proof_sha256"]
        with self.assertRaisesRegex(ValueError, "reused activation"):
            tune.plan(self.case, [a, b], root=self.root)
        b = self.record("chunk")
        b["rounds"][0][0]["sample_id"] = a["rounds"][0][0]["sample_id"]
        with self.assertRaisesRegex(ValueError, "reused activation"):
            tune.plan(self.case, [a, b], root=self.root)

    def test_pricing_and_noise_apply_once(self):
        self.case.update(transfer_cost={"graph": 0.3}, noise=0.04)
        self.register(self.record("graph"), True)
        result = tune.plan(self.case, [], root=self.root)
        self.assertEqual(result["selected"], "graph")
        memory = result["ranking"][0]["memory"]
        self.assertEqual(memory["noise"], 0.04)
        self.assertAlmostEqual(memory["net_lower"], memory["posterior"] - 1.96 * memory["sd"] - 0.3)
        self.case["transfer_cost"]["graph"] = 0.7
        self.assertIn("graph", tune.plan(self.case, [], root=self.root)["held"])

    def test_paired_stream_updates_and_next_screen_agree_at_cost_boundary(self):
        strong = dict(route="probe", posterior=2, sd=0.01, evidence=[dict(id="prior")])
        for threshold in (0.3, 0.4, 0.6):
            with self.subTest(threshold=threshold):
                trial = Decisions()
                trial.setUp()
                self.addCleanup(trial.doCleanups)
                rec = trial.record("graph", 1 / (1 + threshold))
                row = tune.plan(trial.case, [rec], root=trial.root)["observations"][0]
                self.assertEqual(row["control"]["throughput_tps"], 6400)
                self.assertEqual(row["treatment"]["throughput_tps"], 6400 + round(6400 * threshold))
                trial.register(rec, True)
                (entry,) = mem.inventory(trial.root)
                (sample,) = entry["samples"]
                self.assertEqual(sample["gain"], row["gain"])
                self.assertNotEqual(row["gain"], threshold)
                frozen = digest([rec, row, sample])
                for cost, passed in (
                    (math.nextafter(threshold, 0.0), True),
                    (threshold, False),
                    (math.nextafter(threshold, 1.0), False),
                ):
                    fit = tune.calibrate(row, strong, 0.1, cost)
                    self.assertGreater(fit["net_lower"], 0)
                    self.assertEqual(fit["route"] == "review_candidate", passed)
                    trial.case["transfer_cost"] = {"graph": cost}
                    plan = tune.plan(trial.case, [], root=trial.root)
                    self.assertEqual("graph" in plan["held"], not passed)
                    recalled = mem.recommend(sample["target"], root=trial.root, cost=cost)
                    self.assertEqual(recalled["route"] == "avoid", not passed)
                self.assertEqual(digest([rec, row, sample]), frozen)

    def test_paired_failure_never_uses_unmatched_timing_as_a_gain(self):
        rec = self.record("graph", 0.5)
        rec["rounds"][2][1]["requests"][0]["answer_sha256"] = "0" * 64
        self.register(rec, False)
        (entry,) = mem.inventory(self.root)
        self.assertNotIn("comparison_rates", entry)
        self.assertFalse(entry["samples"][0]["matched"])
        self.assertIn("graph", tune.plan(self.case, [], root=self.root)["held"])

    def test_decode_graph_capacity_and_structure(self):
        size = dict(self.case["baseline"], graph=16)
        larger = dict(size, graph=32)
        self.case.update(
            decode_graph_sizes=[16, 32], candidates={"exact": size, "padded": larger}, budget=2
        )
        tune.check_case(self.case)
        target = self.case["target"]
        self.assertNotEqual(tune.features(target, size), tune.features(target, larger))
        structure = dict(linear_layers=48, num_hidden_layers=64, hidden_size=4096)
        self.assertNotEqual(
            tune.features(dict(target, structure=structure), size), tune.features(target, size)
        )
        self.case["decode_graph_sizes"] = [8, 16, 32]
        with self.assertRaisesRegex(ValueError, "graph sizes"):
            tune.check_case(self.case)
        self.case["decode_graph_sizes"] = [16]
        with self.assertRaisesRegex(ValueError, "strategy"):
            tune.check_case(self.case)

    def test_grid_is_bounded_and_excludes_control(self):
        spec = deepcopy(self.case)
        spec.pop("candidates")
        spec["grid"] = dict(prefill_chunk=[16, 4], gdn=[0, 1], graph=[0, 1], mtp=[0, 2])
        case = tune.expand_grid(spec)
        self.assertEqual(len(case["candidates"]), 15)
        self.assertNotIn(case["baseline"], case["candidates"].values())
        spec["allow_mtp"] = False
        with self.assertRaisesRegex(ValueError, "MTP"):
            tune.expand_grid(spec)
        spec["grid"]["mtp"].append(4)
        with self.assertRaisesRegex(ValueError, "split"):
            tune.expand_grid(spec)


class CpuWorkflow(unittest.TestCase):
    def test_run_replay_and_refuse_changed_evidence(self):
        def cli(*args):
            return subprocess.run(
                [sys.executable, "-X", "utf8", "-B", "scripts/switch_loop.py", "p0", *args],
                cwd=ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=180,
            )

        with tempfile.TemporaryDirectory() as work:
            dest = Path(work) / "trial"
            run = cli("cpu", "--out", dest)
            self.assertEqual(run.returncode, 0, run.stderr)
            result = json.loads(run.stdout)
            self.assertEqual(
                result["screening"]["generated_calls"], dict(cpu=320, npu=0, fallback=0)
            )
            self.assertEqual(result["screening"]["terminal"]["next_action"], "budget_review")
            self.assertTrue(result["rewrite"]["rollback"])
            self.assertFalse(result["device_requested"])
            replay = cli("replay", dest)
            self.assertEqual(replay.returncode, 0, replay.stderr)
            self.assertEqual(json.loads(replay.stdout)["verified"], 4)
            result["delta"]["device_compiled"] = True
            for path, data in (
                (dest / "report.json", result),
                (dest / "delta/manifest.json", result["delta"]),
            ):
                path.write_text(json.dumps(data), encoding="utf-8")
            altered = cli("replay", dest)
            self.assertNotEqual(altered.returncode, 0)
            self.assertIn("evidence drift", altered.stderr)


if __name__ == "__main__":
    unittest.main()
