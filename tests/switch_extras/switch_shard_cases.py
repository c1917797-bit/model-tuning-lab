"""Logical partition arithmetic only. No timing and no device probes."""

import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    import switch_shards as shards
    import switch_space
finally:
    sys.path.pop(0)


def _case(*layouts):
    return {"candidates": [dict(tp=tp, dp=dp, pp=pp) for tp, dp, pp in layouts]}


class ShardMathTests(unittest.TestCase):
    def test_enumerated_layouts_are_stable_across_order(self):
        config = json.loads((ROOT / "configs/switch_joint.json").read_text(encoding="utf-8-sig"))
        space = switch_space.enumerate_space(config)
        expected = {(c["tp"], c["dp"], c["pp"]) for c in space["candidates"]}
        report = shards.check(space)
        self.assertGreater(report["checked"], 1)
        self.assertEqual(report["checked"], len(expected))
        self.assertEqual(report["skipped"], [])
        self.assertFalse(report["device_requested"] or report["deployment_permitted"])
        self.assertLess(report["max_abs"], 1e-11)
        space["candidates"].reverse()
        self.assertEqual(report, shards.check(space))
        self.assertEqual(report, json.loads(json.dumps(report, allow_nan=False)))

    def test_mixed_layout_uneven_replicas_and_tail(self):
        report = shards.check(_case((2, 2, 4), (2, 2, 4)))
        self.assertEqual(report["checked"], 1)
        (layout,) = report["layouts"]
        self.assertEqual(layout["requests_per_replica"], [5, 4])
        self.assertEqual(layout["layers_per_stage"], 2)
        self.assertEqual(layout["stage_handoffs"], 3 * 17)
        self.assertEqual(layout["row_sums"], 8 * 17)
        self.assertEqual(layout["chunks"], 17)
        self.assertEqual(layout["tail_chunks"], 7)

    def test_missing_partial_sum_is_rejected(self):
        with patch.object(shards, "_row_sum", lambda parts: parts[0]):
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                shards.check(_case((2, 1, 1)))

    def test_swapped_replica_order_is_rejected(self):
        original = shards._partitioned

        def incorrect(*args):
            output, counts = original(*args)
            return output.roll(1, dims=0), counts

        with patch.object(shards, "_partitioned", incorrect):
            with self.assertRaisesRegex(ValueError, "output mismatch"):
                shards.check(_case((1, 2, 1)))

    def test_invalid_or_unrepresentable_dimensions(self):
        for value in (True, 0, -1, 2**31, 2.5):
            with self.assertRaises(ValueError):
                shards.check(_case((1, 1, value)))
        result = shards.check(_case((3, 1, 1), (1024, 1, 1), (8, 8, 8)))
        self.assertIsNone(result["max_abs"])
        self.assertEqual(result["checked"], 0)
        self.assertEqual(len(result["skipped"]), 3)
        self.assertEqual(
            {row["reason"] for row in result["skipped"]},
            {"cpu_fixture_indivisible", "cpu_fixture_budget"},
        )
