"""Audit independent CPU lifecycle receipts. No shell, model or device needed."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

from switch_prefill_choice_cases import observation

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_prefill_review as review
    import switch_prefill_extend as extend
    from switch_trial import digest


class PrefillReview(unittest.TestCase):
    def setUp(self):
        patched = [observation(b, c) for b in review.BATCHES for c in review.probe.CUTS]
        native = deepcopy(patched)
        for i in range(0, len(native), 3):
            row = observation(native[i]["batch"], (8, 8, 1), failed=True)
            row["top1_changes"] = row["steps"][1]["top1_changes"] = 1
            native[i] = row
        self.prior = dict(
            schema="switch-prefill-probe/v1",
            scope="tiny_qwen3_next_cpu",
            rows=native,
            seed=719,
            synthetic=True,
            torch="2.8.0+cpu",
            transformers="4.57.6",
            decision="review_prefill_state",
            weights_sha256=digest("model"),
            device_requested=False,
            deployment_permitted=False,
            performance_evidence=False,
            tolerance=1e-5,
        )
        self.package = {k + "_sha256": digest(k) for k in ("source", "kernel", "manifest", "patch")}
        records = {
            k: dict(pid=i, probe_sha256=digest(self.prior), package_loaded=False)
            for i, k in enumerate(("native", "restart"), start=1)
        }
        records["disabled"] = dict(
            pid=3,
            rows=native,
            restored_sha256=digest(native),
            weights_sha256=digest("model"),
            ablation={},
            activation=dict(pid=3, active=False, restored=True, hit=0, fallback=0, events=[]),
        )
        group = {}
        for name in review.ARMS:
            step = deepcopy(patched[0]["steps"][1])
            step["native_logit_delta"] = 0 if name == "neither" else 0.1
            step["max_logit_delta"] = 0 if name == "both" else 0.1
            group[name] = step
        events = [
            dict(
                **self.package,
                kind="prefill",
                role="cpu-worker",
                pid=4,
                event="MST_PREFILL_" + tag,
                hit=h,
                fallback=f,
            )
            for tag, h, f in (
                ("ACTIVE", 0, 0),
                ("FALLBACK", 0, 1),
                ("HIT", 1, 2),
                ("ROLLBACK", 40, 144),
            )
        ]
        records["enabled"] = dict(
            pid=4,
            rows=patched,
            restored_sha256=digest(native),
            weights_sha256=digest("model"),
            ablation={str(b): deepcopy(group) for b in review.BATCHES},
            activation=dict(pid=4, active=True, restored=True, hit=40, fallback=144, events=events),
        )
        self.data = records

    def audit(self, data):
        return review._validate(self.prior, self.package, data)

    def test_follow_up_only_when_no_native_cut_attains_the_bound(self):
        for limit in range(1, 17):
            packed, serial = extend.schedules(limit)
            for cut in (packed, serial):
                self.assertEqual((sum(cut), max(cut), cut[-1]), (17, limit, 1))
            self.assertEqual(len(packed), (16 + limit - 1) // limit + 1)
            self.assertFalse(extend.needs_trial([observation(5, packed)], 5, limit))
            self.assertEqual(
                extend.needs_trial([observation(5, serial)], 5, limit),
                len(packed) < len(serial),
            )
        for bad in (False, 0, 17, 7.0):
            with self.assertRaises(ValueError):
                extend.schedules(bad)

    def test_new_limit_requires_a_fresh_complete_observation(self):
        native = self.prior["rows"]
        patched = self.data["enabled"]["rows"]
        self.assertTrue(extend.needs_trial(native, 8, 7))
        packed, serial = extend.schedules(7)
        self.assertEqual(packed, (7, 7, 2, 1))
        self.assertEqual(review.choose(native, patched, batch=8, limit=7)["action"], "review_gap")
        # A good result at another batch cannot cover this gap.
        prior = patched + [observation(5, packed)]
        native = native + [observation(8, serial)]
        self.assertEqual(review.choose(native, prior, batch=8, limit=7)["calls"], 11)
        self.assertEqual(
            review.choose(native, prior + [observation(8, packed)], batch=8, limit=7)["calls"], 4
        )

    def test_isolated_processes_and_native_first_when_it_fits(self):
        review.qualify(self.prior)
        report = self.audit(self.data)
        self.assertEqual(report["required_history"], ["convolution_history", "recurrent_state"])
        self.assertEqual(
            [x["action"] for x in report["choices"]],
            ["reuse_native", "review_patch", "review_gap"] * 4,
        )
        other = deepcopy(self.data)
        for row in other.values():
            row["pid"] += 30
            if "activation" in row:
                row["activation"]["pid"] += 30
                for event in row["activation"]["events"]:
                    event["pid"] += 30
        self.assertEqual(self.audit(other), report)
        self.assertEqual(review._stable(self.data), review._stable(other))
        self.assertNotEqual(digest(self.data), digest(other))

    def test_controls_cannot_be_substituted(self):
        for fault in (
            "reused_pid",
            "marker",
            "hit",
            "off",
            "rollback",
            "restart",
            "weights",
            "step",
            "unchanged",
        ):
            data = deepcopy(self.data)
            on = data["enabled"]
            if fault == "reused_pid":
                data["native"]["pid"] = data["restart"]["pid"]
            if fault == "marker":
                on["activation"]["events"][1]["kernel_sha256"] = digest("another")
            if fault == "hit":
                on["activation"]["hit"] -= 1
            if fault == "off":
                data["disabled"]["activation"]["active"] = True
            if fault == "rollback":
                on["restored_sha256"] = digest(on["rows"])
            if fault == "restart":
                data["restart"]["package_loaded"] = True
            if fault == "weights":
                on["weights_sha256"] = digest("different")
            if fault == "step":
                on["rows"][0]["steps"][1]["cache_max_abs"]["1.key"] = 0.09
            if fault == "unchanged":
                on["rows"][1]["steps"][0]["layer_max_abs"][0] = 1e-7
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.audit(data)

    def test_both_histories_must_be_necessary(self):
        for arm in review.ARMS:
            data = deepcopy(self.data)
            row = data["enabled"]["ablation"]["16"][arm]
            if arm == "neither":
                row["native_logit_delta"] = 0.2
            else:
                row["max_logit_delta"] = 0.01 if arm == "both" else 0
            with self.subTest(arm=arm), self.assertRaises(ValueError):
                self.audit(data)

    def test_no_package_when_fresh_probe_disagrees(self):
        import tempfile

        with tempfile.TemporaryDirectory() as path:
            root = Path(path)
            review._write(root / "input.json", self.prior)
            with (
                patch.object(review, "revision", return_value="1" * 40),
                patch.object(review, "_worker", return_value={"probe_sha256": digest("other")}),
                patch.object(review.delivery, "build") as build,
                self.assertRaisesRegex(ValueError, "did not reproduce"),
            ):
                review.run(root / "input.json", out=root / "out")
            build.assert_not_called()
            self.assertFalse((root / "out").exists())
