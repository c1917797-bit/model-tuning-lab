"""Private, synthetic arrival receipts and local CSVs. No device discovery or deployment."""

from copy import deepcopy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from switch_arrival_path_fixtures import build, _path

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT / "scripts"), *sys.path]):
    import switch_arrival_path as audit
    from switch_trial import digest


def batch(job, j=1, arm="treatment", source="instrumented"):
    pair = job[source]["cells"][0]["pairs"][j]
    return next(b for b in pair if (arm == "control") == (b["arm"] == "control"))


def bind(job, j=1, arm="treatment"):
    b = batch(job, j, arm)
    b["arrival_steps"]["trace_sha256"] = audit.steps.seal(b)
    doc = job["instrumented"]
    b["arrival_order_sha256"] = audit.tail.order_pin(
        b, doc["request_sha256"], doc["cells"][0]["workload_sha256"], j, doc["protocol"]
    )


def repeat(job, root, kind):
    """Add 600 us to each measured post-dispatch window at exactly one ordinal."""
    for j in (1, 2, 3):
        b = batch(job, j)
        b["requests"][0][1]["first_ms"] = 2.6
        if kind in ("comm", "dma"):
            for rank in b["arrival_steps"]["ranks"]:
                for step, (start, end) in zip(
                    rank["steps"][7:],
                    [(24_250_000, 25_300_000), (25_320_000, 26_500_000), (26_800_000, 26_900_000)],
                ):
                    step.update(start_ns=start, end_ns=end)
            b["arrival_path"] = _path(root, b, kind)
        if kind in ("queue", "launch"):
            for rank in b["arrival_steps"]["ranks"]:
                for s, (a, z) in zip(
                    rank["steps"][7:],
                    [(26_000_000, 26_150_000), (26_200_000, 26_390_000), (26_800_000, 26_900_000)],
                ):
                    s.update(start_ns=a, end_ns=z)
            b["arrival_path"] = doc = _path(root, b, "dma")
            h = next(h for h in doc["host"] if h["id"] == "h7_4")
            if kind == "queue":
                h["deps"] = ["hWait4"]
                doc["host"].append(
                    dict(
                        id="hWait4",
                        thread=4,
                        kind="queue",
                        start_ns=24_125_000,
                        end_ns=25_999_000,
                        slots=[4],
                        deps=[],
                    )
                )
            else:
                h["start_ns"] = 24_125_000
        bind(job, j)
    return job


class ArrivalPaths(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        cls.root = Path(tmp.name)
        helper = unittest.TestCase()
        cls.addClassCleanup(helper.doCleanups)
        cls.job = build(helper, cls.root)
        cls.report = audit.replay(cls.job, cls.root)

    def test_only_the_timed_receipt_trains_and_mixed_steps_are_not_kernel_times(self):
        rep = self.report
        self.assertEqual(rep["witness"]["ordinal"], 4)
        self.assertEqual(rep["witness"]["ties"], 3)
        self.assertEqual(rep["instrumented_arms_checked"], 8)
        self.assertFalse(rep["timing_screen_pass"])
        self.assertTrue(rep["synthetic"] and rep["diagnostic_only"])
        for k in (
            "performance_evidence",
            "service_training",
            "quality_evidence",
            "device_requested",
            "deployment_permitted",
        ):
            self.assertFalse(rep[k])
        for private in (
            "prompt_sha256",
            "answer_sha256",
            "sample_id",
            "rank_proofs",
            "kernel_details_",
            'dispatch_ms": 24',
        ):
            self.assertNotIn(private, json.dumps(rep))
        for name, kind in [("control", "compute"), ("treatment", "communication")]:
            panel = rep["arms"][name]
            self.assertEqual(panel["dominant"], kind)
            self.assertEqual(panel["span_ns"], 3 * 1_875_000)
            self.assertEqual(panel["groups"], 3)
            # Four simultaneous TP ranks do not multiply the duration.
            self.assertEqual(panel["by_kind"][kind]["lower_ns"], 3 * (1_680_000 - 400))
            self.assertEqual(panel["counts"][kind], 3 * 2 * 4)
            self.assertEqual(panel["critical_ns"], 3 * (1_679_600 + 2_000))
            self.assertEqual(panel["client_wait_ns"], [125000] * 3)
            self.assertLess(panel["features"][kind], 1)
        self.assertTrue(rep["change"]["shift"])
        self.assertEqual(rep["change"]["review_axes"], [])
        self.assertEqual(rep["change"]["action"], "review_clocks_and_repeat")
        self.assertFalse(rep["change"]["repeated_post_dispatch_regression"])
        self.assertFalse(rep["change"]["causal"] or rep["change"]["automatic_patch"])
        for marked in (
            self.job["instrumented"],
            dict(self.job["instrumented"], protocol=self.job["screen"]["protocol"]),
        ):
            with self.assertRaises(ValueError):
                audit.replay(dict(self.job, screen=marked), self.root)

    def test_separate_cli_replays_the_same_verified_bundle(self):
        path = self.root / "bundle.json"
        path.write_text(json.dumps(self.job), encoding="utf-8")
        command = [
            sys.executable,
            "-B",
            "-X",
            "utf8",
            str(ROOT / "scripts/switch_loop.py"),
            "joint",
            "arrival-path",
            str(path),
            "--exports",
            str(self.root),
        ]
        done = subprocess.run(command, capture_output=True, check=True)
        self.assertEqual(json.loads(done.stdout), self.report)

    def test_a_longer_wait_with_an_unchanged_path_cannot_blame_communication(self):
        job = repeat(deepcopy(self.job), self.root, "slack")
        change = audit.replay(job, self.root)["change"]
        self.assertEqual(change["post_dispatch_delta_ns"], [600000] * 3)
        self.assertEqual(change["delta"]["critical_delta_ns"], 0)
        self.assertEqual(change["delta"]["slack_delta_ns"], 1_800_000)
        self.assertTrue(change["repeated_post_dispatch_regression"])
        self.assertEqual(change["review_axes"], [])

    def test_repeated_regression_suggests_only_evidence_backed_axes(self):
        for kind, leader, axes in [
            ("comm", "communication", ["tp", "dp", "pp"]),
            (
                "dma",
                "memory",
                ["kv_cache_gib", "max_num_seqs", "prefill_chunk", "max_num_batched_tokens"],
            ),
            ("launch", "launch", ["graph"]),
            ("queue", "queue", ["max_num_seqs", "concurrency", "dp"]),
        ]:
            with self.subTest(kind=kind), tempfile.TemporaryDirectory() as d:
                root = Path(d)
                job = repeat(build(self, root, kind="compute"), root, kind)
                out = audit.replay(job, root)
                delta = out["change"]
                self.assertEqual(delta["after"], leader)
                self.assertEqual(delta["review_axes"], axes)
                self.assertTrue(delta["repeated_post_dispatch_regression"])
                self.assertEqual(delta["post_dispatch_delta_ns"], [600000] * 3)
                self.assertFalse(delta["speedup_proven"] or delta["automatic_patch"])
                self.assertEqual(delta["delta"]["by_kind"][leader]["direction"], "increased")
                self.assertEqual(out["arms"]["treatment"]["client_wait_ns"], [125000] * 3)
                self.assertEqual(
                    out["arms"]["treatment"]["by_kind"]["queue"]["lower_ns"],
                    3 * 1_874_000 if kind == "queue" else 0,
                )

    def test_a_single_non_reproduction_or_conflicting_leader_holds_the_advice(self):
        for mode in ("equal", "slack"):
            job = repeat(deepcopy(self.job), self.root, "slack")
            b = batch(job, 2)
            if mode == "equal":
                b["requests"][0][1]["first_ms"] = 2
            else:
                h = next(h for h in b["arrival_path"]["host"] if h["id"] == "h8_4")
                h["deps"] = []  # Prefill 1 now has no declared path to the response.
                b["arrival_path"]["first"][4] += [f"d{k}_7" for k in range(4)]
                b["arrival_path"]["finishes"][4] += [f"d{k}_7" for k in range(4)]
            bind(job, 2)
            result = audit.replay(job, self.root)["change"]
            self.assertEqual(result["review_axes"], [])
            if mode == "slack":
                self.assertIsNone(result["shift"])

    def test_graph_rejects_resealed_missing_ambiguous_and_unrelated_paths(self):
        for mutation, reason in (
            ("other", "endpoint"),
            ("not_all_ranks", "prefill"),
            ("early_host", "before dispatch"),
            ("decode", "prefill"),
            ("dead", "completion dependency"),
            ("other_launch", "unrelated"),
            ("cut", "missing per-request CPU launch"),
            ("late", "endpoint"),
            ("clock", "clock-ambiguous"),
            ("wrong_id", "activation"),
            ("missing_device", "coverage"),
        ):
            job = deepcopy(self.job)
            b = batch(job)
            doc = b["arrival_path"]
            launch = next(h for h in doc["host"] if h["id"] == "h7_4")
            if mutation == "other":
                doc["first"][4] = ["d0_0"]
            elif mutation == "not_all_ranks":
                doc["first"][4].pop()
            elif mutation == "early_host":
                launch["start_ns"] = 24_000_000
            elif mutation == "decode":
                b["requests"][0][1]["first_ms"] = 2.6
                doc["first"][4] = doc["finishes"][4]
            elif mutation == "dead":
                doc["finishes"][4].pop()
            elif mutation == "other_launch":
                launch["deps"] = ["d0_5"]
            elif mutation == "cut":
                doc["device_deps"]["d0_0"] = ["h0_0"]
            elif mutation == "late":
                doc["first"][4] = doc["finishes"][4]
            elif mutation == "clock":
                launch["end_ns"] += 100
                doc["clocks"][0]["event_error_ns"] = 1
            elif mutation == "wrong_id":
                doc["sample_id"] = digest("different")
            elif mutation == "missing_device":
                del doc["device_deps"]["d0_3"]
                reason = "unbound device"
            bind(job)
            with self.subTest(mutation=mutation), self.assertRaisesRegex(ValueError, reason):
                audit.replay(job, self.root)

    def test_scope_and_order_are_enforced_even_for_the_unused_warmup(self):
        for mode in ("scope", "warmup", "capture", "file", "reuse", "plan", "ordinal", "output"):
            job = deepcopy(self.job)
            b = batch(job, 0)
            if mode == "scope":
                job["policy"]["scope"] = "service"
            elif mode == "warmup":
                del b["arrival_path"]
            elif mode == "capture":
                b["arrival_path"]["files"] = batch(job, 1)["arrival_path"]["files"]
                bind(job, 0)
            elif mode == "file":
                b["arrival_path"]["files"][0]["sha256"] = digest("altered")
                bind(job, 0)
            elif mode == "reuse":
                b["rank_proofs"]["0"] = batch(job, 0, source="screen")["rank_proofs"]["0"]
                bind(job, 0)
            elif mode == "plan":
                job["request"]["candidate"] = digest("other")
            elif mode == "ordinal":
                pairs = job["instrumented"]["cells"][0]["pairs"]
                pairs[0], pairs[2] = pairs[2], pairs[0]
            elif mode == "output":
                b["requests"][0][0]["answer_sha256"] = digest("changed")
                bind(job, 0)
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                audit.replay(job, self.root)
