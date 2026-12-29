"""Exercise policy gates and idempotent audit with synthetic input. No training labels."""

from copy import deepcopy
import json
from pathlib import Path
from statistics import median
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_improve as imp
    from switch_trial import digest
finally:
    sys.path.pop(0)


def timing(rates=None, first=None):
    def scores(d):
        return dict(paired_relative_changes=d, median_paired_change=median(d))

    native = dict(
        dominant_tracked="gdn",
        unattributed_ns=30,
        groups=dict(gdn=dict(exclusive_ns=70, share=0.7)),
    )
    return dict(
        scope="offline",
        synthetic=True,
        service_evidence=False,
        device_requested=False,
        deployment_permitted=False,
        state_gate="passed",
        rollback=True,
        decision="diagnostic_only",
        raw_sha256=digest("raw"),
        protocol=dict(
            schema="switch-hybrid-study/v1",
            rounds=imp.study.ROUNDS,
            device="cpu",
            probe_sha256=digest("cpu"),
            operator_sha256=digest("tested"),
        ),
        timing={
            imp.RATE: scores(rates or [-0.1] * 6),
            imp.DECODE: scores([0] * 6),
            imp.FIRST: scores(first or [0] * 6),
        },
        profile={
            p: dict(native=deepcopy(native), patched=deepcopy(native), dominant_changed=False)
            for p in imp.PHASES
        },
    )


def gdn(t):
    profiles = {}
    for phase, key in zip(imp.PHASES, (imp.gdn.CHUNK, imp.gdn.UPDATE)):
        profiles[phase] = dict(
            dominant_tracked=key,
            unattributed_ns=9,
            unattributed_share=0.09,
            groups={key: dict(exclusive_ns=91, share=0.91, inferred_padding_tokens=59)},
        )
    return dict(
        t,
        protocol=dict(
            t["protocol"],
            schema="switch-gdn-profile/v1",
            native_only=True,
            source_file="modeling_qwen3_next.py",
        ),
        profile=profiles,
    )


class Feedback(unittest.TestCase):
    def test_order_effect_does_not_promote(self):
        for rates, latency, why in (
            ([-0.1] * 6, None, "lower_throughput_in_both_orders"),
            ([0.35, -0.01] * 3, None, "inconsistent_or_flat_throughput"),
            ([0.12] * 6, [0.01, -0.2] * 3, "latency_tradeoff"),
            ([0.12] * 6, None, "independent_review_required"),
        ):
            r = imp.compare(timing(rates, latency))
            self.assertEqual(r["reason"], why)
            self.assertFalse(
                r["deployment_permitted"] or r["operator_enabled"] or r["service_evidence"]
            )
            self.assertFalse(r["repeat_identical_comparison"])
            self.assertEqual(r["control"], "native")

    def test_insufficient_attribution_never_selects_an_operator(self):
        data = timing()
        for row in data["profile"].values():
            row["native"]["unattributed_ns"] = 80
        result = imp.compare(data)
        self.assertEqual(result["focus"], [])
        self.assertEqual(result["action"], "review_native_profile")
        data["profile"]["prefill"]["native"]["unattributed_ns"] = 1
        feedback = imp.compare(data)
        profile = gdn(data)
        row = profile["profile"]["prefill"]
        row.update(unattributed_ns=93, unattributed_share=0.93)
        row["groups"][imp.gdn.CHUNK].update(exclusive_ns=7, share=0.07)
        answer = imp.inspect_hotspots(feedback, profile)
        self.assertEqual(set(answer), {"prefill"})
        self.assertEqual(answer["prefill"]["next_action"], "inspect_unattributed_or_tied_time")

    def test_no_service_or_malformed_study(self):
        for change in (
            dict(rollback=False),
            dict(state_gate="failed"),
            dict(synthetic=False),
            dict(device_requested=True),
            dict(deployment_permitted=True),
            dict(service_evidence=True),
        ):
            with self.assertRaises(ValueError):
                imp.compare(dict(timing(), **change))
        for bad in ([0] * 5, [-1] * 6, [True] * 6, [float("inf")] * 6):
            with self.assertRaises(ValueError):
                imp.compare(timing(bad))

    def test_reentry_does_not_run_either_arm_or_reprofile(self):
        source = timing()
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(imp.study, "_source"),
            patch.object(imp.study, "run", return_value=source) as compare,
            patch.object(imp.gdn, "run", return_value=gdn(source)) as profile,
        ):
            root = Path(tmp) / "probe"
            root.mkdir()
            (root / "case.json").write_text("{}")
            dest = Path(tmp) / "result"
            prior = Path(tmp) / "prior"
            new = imp.run(root, prior=prior, out=dest)
            self.assertFalse(new["replayed"])
            self.assertEqual(
                new["targets"]["prefill"]["next_action"], "compare_lengths_around_chunk_boundary"
            )
            self.assertEqual(new["targets"]["decode"]["next_action"], "inspect_convolution_history")
            self.assertEqual(profile.call_args.kwargs, dict(out=dest / "gdn"))
            old = imp.run(root, prior=prior, out=dest)
            self.assertEqual(old, dict(new, replayed=True))
            self.assertEqual(profile.call_args.kwargs, dict(replay=dest / "gdn"))
            self.assertTrue(all(c.kwargs == dict(replay=prior) for c in compare.call_args_list))
            old["feedback"]["operator_enabled"] = True
            (dest / "feedback.json").write_text(json.dumps(old["feedback"]))
            with self.assertRaisesRegex(ValueError, "feedback drift"):
                imp.run(root, prior=prior, replay=dest)
            self.assertEqual(profile.call_count, 2)

    def test_changed_probe_cannot_seed_another_model(self):
        data = timing()
        other = gdn(data)
        other["protocol"]["probe_sha256"] = digest("unrelated")
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(imp.study, "_source"),
            patch.object(imp.study, "run", return_value=data),
            patch.object(imp.gdn, "run", return_value=other),
        ):
            root = Path(tmp) / "probe"
            root.mkdir()
            (root / "case.json").write_text("{}")
            dest = root.parent / "out"
            with self.assertRaisesRegex(ValueError, "different GDN probe"):
                imp.run(root, out=dest)
            self.assertTrue((dest / "failed.json").exists())
            self.assertFalse((dest / "report.json").exists())
            with self.assertRaises(ValueError):
                imp.run(root, out=dest)
