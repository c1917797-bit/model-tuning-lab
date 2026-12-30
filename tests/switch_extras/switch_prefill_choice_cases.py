"""Synthetic per-prefix observations isolate the schedule choice from model execution."""

from copy import deepcopy
from itertools import accumulate
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    from switch_prefill_choice import choose
    from switch_prefill_probe import CUTS, LIMIT


def observation(batch, cuts, *, failed=False):
    steps = []
    for width, prefix in zip(cuts, accumulate(cuts)):
        bad = failed and len(steps) == 1
        steps.append(
            dict(
                width=width,
                prefix=prefix,
                layer_inputs=[[batch, width, 32] for _ in range(3)],
                layer_max_abs=[0, LIMIT, 0],
                cache_max_abs=dict.fromkeys(
                    ("0.conv", "0.recurrent", "1.key", "1.value", "2.conv", "2.recurrent"),
                    2 * LIMIT if bad else 0,
                ),
                max_logit_delta=LIMIT,
                top1_changes=0,
                aligned=not bad,
            )
        )
    return dict(
        batch=batch,
        cuts=list(cuts),
        steps=steps,
        aligned=not failed,
        first_bad_prefix=steps[1]["prefix"] if failed else None,
        top1_changes=0,
        max_logit_delta=LIMIT,
    )


class PrefillChoice(unittest.TestCase):
    def test_four_batches_choose_fewest_observed_calls(self):
        batches = (1, 5, 8, 16)
        native = [observation(b, c, failed=c == (8, 8, 1)) for b in batches for c in CUTS]
        patched = [observation(b, c) for b in batches for c in CUTS]
        before = deepcopy((native, patched))
        for batch in batches:
            for limit, action, cuts, backup in (
                (16, "reuse_native", [16, 1], [16, 1]),
                (8, "review_patch", [8, 8, 1], [8] + [1] * 9),
                (7, "review_gap", None, None),
            ):
                with self.subTest(batch=batch, limit=limit):
                    result = choose(native, patched, batch=batch, limit=limit)
                    self.assertEqual(result["action"], action)
                    self.assertEqual(result["cuts"], cuts)
                    self.assertEqual(result["calls"], len(cuts) if cuts else None)
                    self.assertEqual(result["native_alternative"], backup)
                    for flag in (
                        "performance_evidence",
                        "deployment_permitted",
                        "device_requested",
                    ):
                        self.assertIs(result[flag], False)
            fallback = choose(native, [], batch=batch, limit=8)
            self.assertEqual((fallback["action"], fallback["calls"]), ("reuse_native", 10))
        self.assertEqual(before, (native, patched))

    def test_only_complete_observed_schedules_for_this_batch_are_eligible(self):
        wrong = [
            observation(1, [7, 7, 2, 1]),
            observation(5, [7, 7, 1]),
            observation(5, [7, 7, 3]),
            observation(5, [7, 7, 2, 1], failed=True),
        ]
        for rows in ([], wrong):
            self.assertEqual(choose(rows, [], batch=5, limit=7)["action"], "review_gap")
        # A newly measured seven-token route can close this gap. At equal
        # call counts the native route wins even with a different partition.
        patch = [observation(5, [6, 6, 4, 1])]
        self.assertEqual(choose(wrong, patch, batch=5, limit=7)["action"], "review_patch")
        native = wrong + [observation(5, [7, 6, 3, 1])]
        picked = choose(native, patch, batch=5, limit=7)
        self.assertEqual((picked["action"], picked["cuts"]), ("reuse_native", [7, 6, 3, 1]))
        self.assertEqual(picked, choose(native[::-1], patch, batch=5, limit=7))

    def test_missing_or_falsely_passing_evidence_is_rejected(self):
        good = observation(1, [16, 1])
        for field, value in (
            ("prefix", 16),
            ("width", True),
            ("layer_inputs", [[True, 1, 32]] * 3),
            ("layer_max_abs", [0, 0, LIMIT * 2]),
            ("layer_max_abs", [0, float("nan"), 0]),
            ("cache_max_abs", {}),
            ("cache_max_abs", dict(good["steps"][1]["cache_max_abs"], **{"2.conv": 0.1})),
            ("max_logit_delta", -1),
            ("max_logit_delta", 2 * LIMIT),
            ("top1_changes", 1),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                bad = deepcopy(good)
                bad["steps"][1][field] = value
                choose([good], [bad], batch=1, limit=16)
        failed = observation(1, [8, 8, 1], failed=True)
        for change in (
            dict(aligned=True),
            dict(first_bad_prefix=17),
            dict(steps=failed["steps"][:-1]),
            dict(top1_changes=1),
            dict(max_logit_delta=0),
        ):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                choose([dict(failed, **change)], [], batch=1, limit=8)

    def test_duplicate_rows_and_invalid_requests_are_rejected(self):
        same = [observation(1, [8, 8, 1], failed=failed) for failed in (False, True)]
        for native, patched in ((same, []), ([], same)):
            with self.assertRaisesRegex(ValueError, "duplicate"):
                choose(native, patched, batch=1, limit=8)
        for batch, limit in ((True, 8), (2, 8), (1, 0), (1, True), (1, 8.0)):
            with self.assertRaises(ValueError):
                choose([], [], batch=batch, limit=limit)
