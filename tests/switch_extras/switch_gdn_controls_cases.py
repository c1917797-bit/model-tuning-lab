"""Synthetic counterexamples for the four-arm diagnostic. No time measurement."""

from collections import Counter
from copy import deepcopy
from itertools import permutations
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_gdn_controls as c
    import switch_gdn_diagnose as d
    from switch_trial import digest
finally:
    sys.path.pop(0)


def controls():
    return dict(prompts={f"{n}-{i}": [i] * n for n in c.LENGTHS for i in range(2)})


def fixture():
    blocks = {}
    for i in range(4):
        for stage, key, num, block, arm in c.schedule(dict(controls=controls()), i):
            if stage != "timing" or not key.startswith("5-") or num != 4:
                continue
            active = arm == "patched"
            blocks.setdefault((i, key, block), {})[arm] = {
                c.RATE: 12 if active else 10,
                c.FIRST: 4 if active else 6,
                c.DECODE: 3,
            }
    return blocks


def compare(blocks):
    return {k: c._contrast(blocks, *arms) for k, arms in c.CONTRASTS.items()}


class ControlCases(unittest.TestCase):
    def test_equal_slot_position_relative_order_and_carryover(self):
        plan = dict(controls=controls())
        for a in c.ARMS:
            self.assertEqual({c.slots(i)[a] for i in range(c.PROCESSES)}, set(range(4)))
        for i in range(4):
            rows = list(c.schedule(plan, i))
            self.assertEqual(len(rows), 216)
            self.assertEqual({r[0] for r in rows[:24]}, {"profile"})
            self.assertEqual({r[0] for r in rows[24:]}, {"timing"})
            for key in plan["controls"]["prompts"]:
                for size in c.OUTPUTS:
                    groups = [
                        [r[-1] for r in rows[24:] if r[1:4] == (key, size, j)] for j in range(4)
                    ]
                    self.assertTrue(all(set(p) == set(c.ARMS) for p in zip(*groups)))
                    self.assertEqual(
                        Counter((a, b) for g in groups for a, b in zip(g, g[1:])),
                        Counter(permutations(c.ARMS, 2)),
                    )
                    for a, b in permutations(c.ARMS, 2):
                        self.assertEqual(sum(r.index(a) < r.index(b) for r in groups), 2)

    def test_do_not_credit_fallback_or_suppress_adverse_prompt_and_process(self):
        blocks = fixture()
        r = compare(blocks)
        self.assertAlmostEqual(r["overall"][c.RATE]["paired_change"], 0.2)
        self.assertEqual(c._interpret(5, r), "new_inputs_needed")
        self.assertEqual(c._interpret(64, r), "fallback_only")
        for (i, key, _), arms in blocks.items():
            if i == 0:
                arms["patched"][c.DECODE] = 4
        self.assertEqual(c._interpret(5, compare(blocks)), "hold_latency")
        for (i, key, _), arms in blocks.items():
            if key == "5-1":
                arms["patched"][c.RATE] = 8
        self.assertEqual(c._interpret(5, compare(blocks)), "hold_throughput")
        blocks.popitem()
        with self.assertRaisesRegex(ValueError, "missing block"):
            compare(blocks)

    def test_flag_native_repeat_and_dispatch_confounding(self):
        blocks = fixture()
        for arms in blocks.values():
            arms["repeat"][c.RATE] = 13
        self.assertEqual(c._interpret(5, compare(blocks)), "hold_native_variation")
        for arms in blocks.values():
            arms["repeat"][c.RATE] = 10
            arms["placebo"][c.RATE] = 14
        self.assertEqual(c._interpret(5, compare(blocks)), "hold_dispatch_contrast")

    def test_original_four_token_answer_cannot_prove_sixteen_steps(self):
        tokens = [digest(i) for i in range(16)]
        row = dict(
            stamp_ns=list(range(100, 117)),
            step_ns=[1] * 16,
            tokens_sha256=digest(tokens),
            events=[],
        )
        end, metrics = c._clock(row, 99, tokens, 16)
        self.assertEqual(end, 116)
        self.assertEqual(metrics[c.RATE], 1e9)
        for override in (
            dict(stamp_ns=list(range(100, 105))),
            dict(tokens_sha256=digest(tokens[:4])),
            dict(step_ns=[1] * 15 + [2]),
            dict(events=["profile"]),
        ):
            with self.assertRaisesRegex(ValueError, "timing"):
                c._clock(dict(row, **override), 99, tokens, 16)

    def test_first_fallback_event_is_not_the_final_hit_total(self):
        arm = "placebo"
        built = {k: digest(k) for k in c.compare.HASHES}
        plan = dict(controls=dict(controls(), placebo=built))
        base = dict(kind=arm, pid=11, role="cpu-worker", **built)
        events = [
            dict(base, event="MST_GDN_" + tag, hit=h, fallback=f)
            for tag, h, f in (
                ("ACTIVE", 0, 0),
                ("HIT", 1, 0),
                ("FALLBACK", 2, 1),
                ("ROLLBACK", 6, 2),
            )
        ]
        stats = dict(pid=11, active=True, restored=True, hit=6, fallback=2, events=events)
        raw = dict(pid=11, stats={arm: stats})
        rows = [
            dict(stage="profile", key="5-0", before=[0, 0], after=[2, 0]),
            dict(stage="profile", key="64-1", before=[2, 0], after=[2, 2]),
            dict(stage="timing", key="63-0", before=[2, 2], warm_counts=[4, 2], after=[6, 2]),
        ]
        c._events(plan, raw, arm, rows)
        for k, bad in (
            ("hit", 6),
            ("kind", "chunk"),
            ("pid", 12),
            ("kernel_sha256", digest("foreign")),
        ):
            drift = deepcopy(raw)
            drift["stats"][arm]["events"][2][k] = bad
            with self.assertRaisesRegex(ValueError, "identity"):
                c._events(plan, drift, arm, rows)
        rows[-1]["warm_counts"] = [3, 2]
        with self.assertRaisesRegex(ValueError, "wrong hit"):
            c._events(plan, raw, arm, rows)

    def test_only_a_replayed_adverse_cpu_decision_can_drive_controls(self):
        report = dict(
            scope="offline",
            synthetic=True,
            service_evidence=False,
            operator_enabled=False,
            device_requested=False,
            deployment_permitted=False,
            control="native",
            next_action="retain_native",
            rows={
                "5": dict(
                    action="hold_latency",
                    timing={
                        d.feedback.RATE: dict(median_paired_change=0.2),
                        d.feedback.DECODE: dict(native_first=0.04, patched_first=0.05),
                    },
                ),
                "63": dict(expected_dispatch="hit"),
                "64": dict(action="fallback_only"),
            },
        )
        self.assertEqual(d.qualify(report)["short"], 5)
        for changed in (
            dict(scope="service"),
            dict(device_requested=True),
            dict(synthetic=False),
            dict(control="patched"),
            dict(next_action="inspect_length_gate"),
        ):
            with self.assertRaises(ValueError):
                d.qualify(dict(report, **changed))
        report["rows"]["5"]["timing"][d.feedback.DECODE]["patched_first"] = -0.01
        with self.assertRaises(ValueError):
            d.qualify(report)
