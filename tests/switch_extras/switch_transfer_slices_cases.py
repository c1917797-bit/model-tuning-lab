"""Synthetic, already scored targets for the transfer diagnostic. No external records."""

from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
try:
    import switch_transfer_slices as slices
    import switch_joint_holdout as holdout
    from switch_trial import digest
finally:
    sys.path.pop(0)


def _trial(index, model, gain, *, abstain=False):
    predictions = dict(zero=0.0, nearest=0.4, calibrated=None if abstain else 0.4)
    return dict(
        id=f"private-target-{index}",
        context=dict(model=model, dominant="compute" if index % 2 else "communication"),
        predictions=predictions,
        attempts=dict(zero=False, nearest=True, calibrated=not abstain),
        gain=gain,
        unsafe_or_unprofitable=gain is None or gain <= 0,
        errors={
            key: abs(value - gain)
            for key, value in predictions.items()
            if gain is not None and value is not None
        },
    )


class TransferSlices(unittest.TestCase):
    def test_pooled_gain_masks_the_second_models_failure(self):
        rows = [_trial(i, "A", 0.4) for i in range(10)] + [_trial(10, "B", -0.1)]
        charged = {row["id"]: 10**9 for row in rows}
        before = deepcopy(rows)
        pooled = holdout._strategy(rows, "calibrated")
        self.assertAlmostEqual(pooled["negative_transfer_rate"], 1 / 11)
        self.assertLess(pooled["mae"], holdout._strategy(rows, "zero")["mae"])
        report = slices.summarize(rows, charged=charged)
        groups = report["by"]["model"]
        a = groups["A"]["strategies"]["calibrated"]
        b = groups["B"]["strategies"]["calibrated"]
        self.assertEqual(a["attempts"], 10)
        self.assertEqual(b["negative_transfer_rate"], 1)
        self.assertEqual(b["negative_transfer_card_ns"], 10**9)
        self.assertAlmostEqual(a["paired_mae_delta_vs_zero"], -0.4)
        self.assertAlmostEqual(b["paired_mae_delta_vs_zero"], 0.4)
        macro = report["equal_model"]
        self.assertEqual(macro["models"], 2)
        self.assertEqual(macro["common_models"], 2)
        self.assertEqual(macro["common_mae"]["calibrated"], 0.25)
        self.assertEqual(macro["common_mae"]["zero"], 0.25)
        self.assertEqual(macro["negative_transfer_rate"]["calibrated"], 0.5)
        self.assertEqual(macro["attempted_models"]["calibrated"], 2)
        self.assertEqual(macro["attempted_models"]["zero"], 0)
        self.assertIsNone(macro["negative_transfer_rate"]["zero"])
        for axis in report["by"].values():
            self.assertEqual(sum(r["targets"] for r in axis.values()), 11)
            self.assertEqual(sum(r["spent_card_ns"] for r in axis.values()), 11 * 10**9)
        self.assertNotIn("private-target", json.dumps(report, allow_nan=False))
        self.assertEqual(rows, before)

    def test_abstention_and_unmatched_have_different_denominators(self):
        rows = [_trial(1, "A", 0.4), _trial(2, "B", None), _trial(3, "C", 0.2, abstain=True)]
        report = slices.summarize(rows)
        macro, groups = report["equal_model"], report["by"]["model"]
        self.assertEqual(macro["models"], 3)
        self.assertEqual(macro["common_models"], 1)
        self.assertEqual(macro["attempted_models"]["nearest"], 3)
        self.assertEqual(macro["attempted_models"]["calibrated"], 2)
        self.assertEqual(macro["negative_transfer_rate"]["calibrated"], 0.5)
        self.assertEqual(macro["negative_transfer_rate"]["nearest"], 1 / 3)
        self.assertEqual(groups["B"]["common"]["count"], 0)
        self.assertEqual(groups["C"]["strategies"]["calibrated"]["abstained"], 1)
        self.assertNotIn("spent_card_ns", groups["A"])
        self.assertNotIn("attempt_card_ns", groups["A"]["strategies"]["nearest"])

    def test_exact_costs_and_threshold_do_not_use_mixed_windows(self):
        rows = [_trial(1, "A", None), _trial(2, "A", 0.1)]
        for row in rows:
            row.update(unsafe_or_unprofitable=True, cost=dict(window_card_seconds=1000))
        charged = {rows[0]["id"]: 2**60 + 1, rows[1]["id"]: 2}
        result = slices.summarize(rows, charged=charged, threshold=0.1)
        stats = result["by"]["model"]["A"]["strategies"]["calibrated"]
        self.assertEqual(stats["negative_transfer_card_ns"], 2**60 + 3)
        self.assertEqual(stats["no_net_gain_card_ns"], 2)
        self.assertEqual(stats["unmatched_card_ns"], 2**60 + 1)
        self.assertEqual(stats["nonpositive_gain_card_ns"], 0)
        for bad in (
            {},
            dict(charged, extra=5),
            {k: True for k in charged},
            {k: 0 for k in charged},
        ):
            with self.assertRaises(ValueError):
                slices.summarize(rows, charged=bad)
        with self.assertRaises(ValueError):
            slices.summarize([rows[0], rows[0]])

    def test_descriptors_hide_workload_and_distinguish_pipeline_order(self):
        protocol = dict(
            name="joint-stream/v1",
            dominant="compute",
            control=dict(tp=4, dp=1, pp=1),
            treatment=dict(tp=2, dp=1, pp=2),
            hardware=dict(devices=4),
            traffic={"private_arrivals": [0, 3]},
            workloads=[dict(private_prompt="hidden")],
            pipeline=dict(layer_types=["full", "linear"], control=[2], treatment=[1, 1]),
        )
        record = dict(environment=dict(model="A", structure=dict(layers=2)), protocol=protocol)
        result = slices.describe(record)
        self.assertEqual(result["parallelism"], "tp4-dp1-pp1->tp2-dp1-pp2")
        self.assertEqual(result["hardware_sha256"], digest(protocol["hardware"]))
        self.assertEqual(result["structure_sha256"], digest(record["environment"]["structure"]))
        self.assertEqual(result["workloads_sha256"], digest(protocol["workloads"]))
        self.assertEqual(result["traffic_sha256"], digest(protocol["traffic"]))
        self.assertEqual(result["pp_layout_sha256"], digest(protocol["pipeline"]))
        self.assertNotIn("private", json.dumps(result))
        protocol["pipeline"]["layer_types"].reverse()
        self.assertNotEqual(slices.describe(record)["pp_layout_sha256"], result["pp_layout_sha256"])
        del protocol["pipeline"]
        self.assertEqual(slices.describe(record)["pp_layout_sha256"], "unknown")

    def test_no_targets_or_unidentified_model_cannot_imply_zero_risk(self):
        empty = slices.summarize([], charged={})
        self.assertTrue(all(not groups for groups in empty["by"].values()))
        row = _trial(0, "unknown", 0.1)
        one = slices.summarize([row])
        self.assertEqual(one["by"]["model"]["unknown"]["targets"], 1)
        self.assertEqual(one["equal_model"]["unknown_targets"], 1)
        for result in (empty, one):
            macro = result["equal_model"]
            self.assertEqual(macro["common_models"], 0)
            self.assertIsNone(macro["common_mae"]["calibrated"])
            self.assertIsNone(macro["negative_transfer_rate"]["calibrated"])

    def test_large_finite_means_remain_json_numbers(self):
        rows = [_trial(i, model, 1.7e308) for i, model in enumerate(("A", "A", "B"))]
        result = slices.summarize(rows)
        self.assertEqual(result["equal_model"]["common_mae"]["calibrated"], 1.7e308)
        json.dumps(result, allow_nan=False)
        for value in (float("inf"), 10**400):
            rows[0]["errors"]["calibrated"] = value
            with self.assertRaises(ValueError):
                slices.summarize(rows)


if __name__ == "__main__":
    unittest.main()
