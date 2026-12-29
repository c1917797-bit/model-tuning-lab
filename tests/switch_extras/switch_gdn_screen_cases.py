"""Synthetic order, identity and timing counterexamples. These clocks are not benchmarks."""

from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import switch_gdn_profile_cases as fixtures

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_gdn_compare as scoring
    import switch_gdn_screen as screen
    from switch_trial import digest
finally:
    sys.path.pop(0)


def dispatch(plan, active, hits):
    events = []
    if active:
        labels = (("ACTIVE", 0), ("HIT", 1), ("ROLLBACK", hits))
        for name, value in labels:
            events.append(
                dict(
                    role="cpu-worker",
                    pid=123,
                    kind="chunk",
                    event="MST_GDN_" + name,
                    hit=value,
                    fallback=0,
                    **{k: plan["built"][k] for k in scoring.HASHES},
                )
            )
    return dict(
        events=events, active=active, restored=True, pid=123, hit=hits if active else 0, fallback=0
    )


class Compare(unittest.TestCase):
    def setUp(self):
        src = fixtures.GdnProfile()
        src.setUp()
        plan = dict(
            built={k: digest(k) for k in (*scoring.HASHES, "archive_sha256")},
            kind="chunk",
            sites=src.proto["sites"],
            base=dict(reference_sha256=digest("gold"), weights_sha256=digest("weights")),
            answer=digest("answer"),
            boundary=[dict(length=16, decode_steps=0, eligible=True)],
        )
        self.plan = plan

        def common(mode):
            return dict(
                mode=mode,
                pid=123,
                run_id=digest(mode),
                plan_sha256=digest(plan),
                source_sha256=plan["built"]["source_sha256"],
                isolated=True,
                reference_sha256=digest("gold"),
                after_sha256=digest("gold"),
                restored=True,
                weights_sha256=digest("weights"),
                package_present=mode != "uninstalled",
                worker_switch=None if mode == "uninstalled" else "0" if mode == "disabled" else "1",
            )

        self.controls = {}
        for mode in scoring.MODES:
            active = mode == "enabled"
            control = common(mode)
            row = dict(
                case=plan["boundary"][0],
                native=digest("native"),
                first_step=digest("first"),
                actual=digest("native"),
                restored=digest("native"),
                stats=dispatch(plan, active, 2),
            )
            self.controls[mode] = dict(
                control,
                active_layers=[0, 2] if active else [],
                stats=dispatch(plan, active, 2),
                boundary=[row],
            )
        cursor = 1

        def stamp(t):
            nonlocal cursor
            points = [cursor + i * t for i in range(5)]
            cursor = points[-1] + 1
            return dict(stamp_ns=points, step_ns=[t] * 4, events=[], tokens_sha256=digest("answer"))

        samples = []
        for stage, pair, arm in scoring.schedule():
            active = arm == "patched"
            row = dict(
                stage=stage,
                pair=pair,
                arm=arm,
                active_layers=[0, 2] if active else [],
                stats=dispatch(plan, active, 4),
                warm_counts=[2 if active else 0, 0],
                warmup=stamp(500000 if active else 10),
            )
            if stage == "timing":
                row["measured"] = stamp(5000 if active else 10000)
            else:
                windows = deepcopy(src.raw["runs"][0]["windows"])
                for w in windows:
                    for part in [w, *w["events"]]:
                        part["start_ns"] += cursor
                        part["end_ns"] += cursor
                cursor = windows[-1]["end_ns"] + 100
                row.update(windows=windows, reference_sha256=digest("gold"))
            samples.append(row)
        self.raw = dict(common("measure"), controls_sha256=digest(self.controls), samples=samples)

    def test_isolate_measured_calls_and_keep_disabled_even_after_positive_screen(self):
        r = scoring.summarize(self.controls, self.raw, self.plan)
        metrics = r["timing"][scoring.feedback.RATE]
        self.assertEqual(metrics["median_paired_change"], 1)
        self.assertEqual(metrics["improved"], 24)
        self.assertEqual(r["action"], "independent_cpu_review")
        self.assertFalse(r["deployment_permitted"] or r["service_evidence"])
        self.assertEqual(r["profile"]["prefill"]["native"]["gdn_calls"], 8)
        self.assertEqual(r["profile"]["decode"]["patched"]["gdn_calls"], 24)

    def test_mixed_order_or_latency_regression_held(self):
        m = scoring.summarize(self.controls, self.raw, self.plan)["timing"]
        rate = m[scoring.feedback.RATE]
        rate["native_first"] = -0.01
        self.assertEqual(scoring.decision(m), "hold_throughput")
        rate["native_first"] = 0.05
        rate["improved"] = 15
        self.assertEqual(scoring.decision(m), "hold_throughput")
        rate["improved"] = 16
        m[scoring.feedback.FIRST]["patched_first"] = 0.01
        self.assertEqual(scoring.decision(m), "hold_latency")

    def test_bad_process_identity_rollback_and_uninstall(self):
        for fault in ("role", "count", "uninstall", "boundary", "worker", "hits", "process"):
            controls = deepcopy(self.controls)
            active = controls["enabled"]
            if fault == "role":
                active["stats"]["events"][1]["role"] = "wrong"
            if fault == "count":
                active["stats"]["events"][-1]["hit"] = 0
            if fault == "uninstall":
                controls["uninstalled"]["package_present"] = True
            if fault == "boundary":
                active["boundary"][0]["restored"] = digest("different")
            if fault == "worker":
                active["run_id"] = controls["disabled"]["run_id"]
            if fault == "hits":
                active["active_layers"] = [0]
            if fault == "process":
                controls.pop("uninstalled")
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                scoring.check_controls(controls, self.plan)

    def test_reject_swapped_timings_and_forged_profiles(self):
        for fault in ("swap", "cache", "hook", "clock", "cold", "bind", "shape", "truncated"):
            raw = deepcopy(self.raw)
            samples = raw["samples"]
            if fault == "swap":
                samples[1], samples[0] = samples[0], samples[1]
            if fault == "cache":
                samples[-1]["reference_sha256"] = digest("changed KV")
            if fault == "hook":
                samples[1]["measured"]["events"].append({})
            if fault == "clock":
                samples[1]["measured"]["stamp_ns"][2] -= 1
            if fault == "cold":
                samples[1]["warm_counts"] = [0, 0]
            if fault == "bind":
                raw["controls_sha256"] = digest("old")
            if fault == "shape":
                samples[-1]["windows"][1]["events"][0]["input_shapes"] = []
            if fault == "truncated":
                samples.pop()
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                scoring.summarize(self.controls, raw, self.plan)

    def test_incomplete_worker_cannot_launch_timing(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            (root / "delivery").mkdir()
            controls = deepcopy(self.controls)
            controls["disabled"]["active_layers"] = [2]

            def worker(probe, path, stage, mode, plan):
                self.assertNotEqual(mode, "measure")
                if mode == "uninstalled":
                    self.assertIsNone(stage)
                return controls[mode]

            with patch.object(screen, "_worker", worker), self.assertRaises(ValueError):
                screen._collect(root, root, self.plan)
            self.assertFalse((root / "samples.json").exists())


class Selection(unittest.TestCase):
    def setUp(self):
        scope = dict(
            scope="offline",
            synthetic=True,
            device_requested=False,
            service_evidence=False,
            deployment_permitted=False,
        )
        self.data = dict(
            scope,
            feedback=dict(
                scope, control="native", operator_enabled=False, focus=["prefill", "decode"]
            ),
            targets=dict(
                prefill=dict(
                    largest_tracked="chunk_gated_delta_rule",
                    next_action="compare_lengths_around_chunk_boundary",
                    within_gdn=dict(inferred_padding_tokens=59),
                ),
                decode=dict(
                    largest_tracked="causal_conv1d_update",
                    next_action="inspect_convolution_history",
                ),
            ),
            followup=dict(
                scope,
                completed=dict(
                    prefill=dict(
                        diagnostic="lengths",
                        boundary={
                            "64_to_65": dict(median_forward_ratio=1.2, median_reverse_ratio=1.1)
                        },
                    ),
                    decode=dict(
                        diagnostic="convolution",
                        totals=dict(computed_macs=26, used_macs=13, discarded_macs=13),
                    ),
                ),
            ),
        )

    def test_no_forced_candidate_when_evidence_disagrees(self):
        self.assertEqual(set(screen.candidates(self.data)), {"chunk", "conv"})
        done = self.data["followup"]["completed"]
        done["prefill"]["boundary"]["64_to_65"]["median_reverse_ratio"] = 0.99
        self.assertEqual(list(screen.candidates(self.data)), ["conv"])
        done["decode"]["totals"]["discarded_macs"] = 99
        self.assertEqual(screen.candidates(self.data), {})
        self.data["service_evidence"] = True
        with self.assertRaises(ValueError):
            screen.candidates(self.data)

    def test_invalid_prior_folder_does_not_trigger_workers(self):
        with tempfile.TemporaryDirectory() as d, patch.object(screen, "_worker") as worker:
            root = Path(d)
            (root / "out").mkdir()
            with self.assertRaises(ValueError):
                screen.run(root / "probe", feedback_dir=root / "feedback", out=root / "out")
            worker.assert_not_called()
