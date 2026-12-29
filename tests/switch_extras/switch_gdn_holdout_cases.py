"""Synthetic holdout invariants, not performance or model-quality evidence."""

from collections import Counter
from copy import deepcopy
from pathlib import Path
import sys
import unittest

import switch_gdn_screen_cases as fixture

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_gdn_holdout as holdout
    import switch_gdn_validation as v
    from switch_trial import digest
finally:
    sys.path.pop(0)


def pairs():
    values = {k: 10 for k in (v.FIRST, v.DECODE, v.RATE)}
    return [
        dict(
            first=v.ARMS[j % 2],
            process=i,
            key=key,
            native=values.copy(),
            patched={v.FIRST: 7, v.DECODE: 9, v.RATE: 13},
        )
        for i in range(3)
        for key in ("A", "B")
        for j in range(4)
    ]


class Holdout(unittest.TestCase):
    def test_only_a_positive_native_chunk_screen_can_start(self):
        chunk = dict(action="independent_cpu_review")
        ok = dict(
            replayed=True,
            scope="offline",
            synthetic=True,
            operator_enabled=False,
            service_evidence=False,
            control="native",
            deployment_permitted=False,
            device_requested=False,
            results={"chunk": chunk},
        )
        self.assertEqual(holdout.approved(ok), chunk)
        for changed in (
            dict(replayed=False),
            dict(operator_enabled=True),
            dict(synthetic=False),
            dict(control="patched"),
            dict(results={"conv": chunk}),
            dict(results={"chunk": dict(action="hold_latency")}),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                holdout.approved(dict(ok, **changed))

    def test_both_orders_per_prompt_before_timing(self):
        items = v.inputs()
        self.assertEqual(len(items), 16)
        self.assertEqual(len({digest(x) for x in items.values()}), len(items))
        self.assertTrue(all(x != (v.study.PROMPT * 25)[: len(x)] for x in items.values()))
        plan = dict(holdout=dict(prompts=items))
        for index in range(3):
            order = list(v.schedule(plan, index))
            self.assertEqual(len(order), 160)
            self.assertEqual(set(order[:32]), {("profile", k, 0, a) for k in items for a in v.ARMS})
            self.assertEqual(
                set(order[32:]),
                {("timing", k, j, a) for k in items for j in range(4) for a in v.ARMS},
            )
            counts = Counter()
            for left, right in zip(order[::2], order[1::2]):
                self.assertEqual(left[:3], right[:3])
                self.assertNotEqual(left[-1], right[-1])
                if left[0] == "timing":
                    counts[left[1], left[-1]] += 1
            self.assertEqual(counts, Counter({(k, a): 2 for k in items for a in v.ARMS}))

    def test_never_credit_a_faster_native_fallback(self):
        self.assertEqual(v._statistics(pairs(), 5)["action"], "replicated_on_cpu")
        for n in (64, 65, 120):
            row = v._statistics(pairs(), n)
            self.assertEqual(row["action"], "fallback_only")
            self.assertTrue(row["exceeds_example_limit"])
        with self.assertRaisesRegex(ValueError, "orders"):
            v._statistics(pairs()[1:], 5)

    def test_aggregate_cannot_hide_process_prompt_or_latency_regression(self):
        values = pairs()
        for row in values[:8]:
            row["patched"][v.RATE] = 9
        result = v._statistics(values, 16)
        self.assertEqual(result["action"], "hold_inconsistent")
        self.assertEqual(result["timing"][v.RATE]["improved"], 16)
        values = pairs()
        for row in values:
            if row["key"] == "A" and row["process"] != 1:
                row["patched"][v.FIRST] = 11
        self.assertEqual(v._statistics(values, 32)["action"], "hold_inconsistent")
        for row in values:
            if row["first"] == "patched":
                row["patched"][v.DECODE] = 11
        self.assertEqual(v._statistics(values, 48)["action"], "hold_latency")

    def test_reject_instrumented_timing_wrong_reference_and_stage_drift(self):
        original = fixture.Compare()
        original.setUp()
        plan = dict(original.plan, holdout=dict(prompts={"A": list(v.study.PROMPT)}))
        slot = ("timing", "A", 0, "patched")
        row = dict(original.raw["samples"][1], key="A")
        answer = digest("answer")
        self.assertGreater(v._read_sample(row, slot, plan, original.raw, 0, answer), 0)
        for changed in (
            dict(windows=[]),
            dict(active_layers=[]),
            dict(warm_counts=[0, 2]),
            dict(key="B"),
            dict(measured=dict(row["measured"], events=["hook"])),
        ):
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                v._read_sample(dict(row, **changed), slot, plan, original.raw, 0, answer)
        wrong = deepcopy(plan)
        wrong["holdout"]["prompts"]["A"] = list(range(64))
        with self.assertRaisesRegex(ValueError, "dispatch"):
            v._read_sample(row, slot, wrong, original.raw, 0, answer)
        with self.assertRaisesRegex(ValueError, "greedy"):
            v._read_sample(row, slot, plan, original.raw, 0, digest("different"))
        with self.assertRaisesRegex(ValueError, "clock"):
            v._read_sample(row, slot, plan, original.raw, row["measured"]["stamp_ns"][-1], answer)

    def test_old_output_is_never_remeasured(self):
        with self.assertRaisesRegex(ValueError, "separate holdout output"):
            holdout.run(
                Path("probe"), None, Path("feedback"), Path("screen"), out=Path("screen/inner")
            )
