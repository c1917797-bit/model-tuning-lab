"""Synthetic clocks for feasibility-first ranking of the two measured schedules."""

from copy import deepcopy
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_onset_policy as onset
    from switch_feasible_policy import confirm, decide
    from switch_gdn_controls import ARMS, SQUARE


def panel(*, original=700, tail=900, first=120, same=False):
    def clock(prefill, step=100):
        return onset.durations(dict(prefill_ns=prefill, steps_ns=[step] + [100] * 7), 30, 10)

    times = dict(
        native=clock(1200),
        repeat=clock(1200),
        patched=clock(original, first),
        placebo=clock(original, first) if same else clock(tail),
    )
    rows = [
        dict(worker=w, block=b, order=[ARMS[k] for k in SQUARE[(w + b) % 4]], times=times)
        for w in range(2)
        for b in range(8)
    ]
    direct = onset.compare(rows, same)
    limit = 5 if same else 8
    return [
        dict(
            batch=8,
            limit=limit,
            family=f,
            input=f"{f}-8",
            native=[limit] + [1] * (24 - limit),
            patched=([5, 5, 5, 1] if same else [8, 8]) + [1] * 8,
            tail=([5, 5, 5, 1] if same else [8, 7, 1]) + [1] * 8,
            previous="negative_control",
            prior_action="retain_native",
            prior_reason="last_regression",
            direct=deepcopy(direct),
        )
        for f in ("distinct", "shared")
    ]


class FeasiblePolicy(unittest.TestCase):
    def test_slower_alternative_is_the_only_one_safe_against_native(self):
        pair = panel()
        old = onset.choose(pair)
        self.assertTrue(old["split_supported"])
        self.assertFalse(old["split_beats_original"] or old["original_supported"])
        self.assertEqual(old["cuts"], pair[0]["native"])
        result = decide(pair)
        self.assertEqual(result["eligible"], ["tail"])
        self.assertEqual((result["selected"], result["cuts"]), ("tail", pair[0]["tail"]))

    def test_rank_only_after_both_prompt_families_clear_native(self):
        faster = panel(first=100, original=900, tail=700)
        self.assertEqual(decide(faster)["selected"], "tail")
        # A first-step slowdown relative to the original defeats a direct switch.
        conflict = panel(first=80, original=900, tail=700)
        together = [faster[0], conflict[1]]
        result = decide(together)
        self.assertEqual(result["eligible"], ["patched", "tail"])
        self.assertEqual(result["selected"], "patched")
        neither = panel(first=120, tail=1500)
        self.assertEqual(decide([faster[0], neither[1]])["selected"], "native")
        for change in (dict(stable=False), dict(total_supported=False), dict(veto=["first"])):
            altered = deepcopy(faster)
            altered[0]["direct"]["tail"].update(change)
            self.assertEqual(decide(altered)["eligible"], ["patched"])

    def test_identical_cuts_do_not_compete_twice(self):
        pair = panel(first=100, same=True)
        self.assertEqual(decide(pair)["eligible"], ["patched"])
        pair[0]["direct"]["tail"] = pair[0]["direct"]["original"]
        with self.assertRaises(ValueError):
            decide(pair)

    def test_two_matching_selections_required_and_replay_is_not_a_repeat(self):
        old = panel()
        frozen = deepcopy(old)
        result = confirm(old, panel(tail=920)[::-1])
        self.assertEqual((result["selected"], result["review"]), ("tail", True))
        self.assertFalse(result["default_enabled"] or result["deployment_permitted"])
        self.assertEqual(result["cuts"], old[0]["tail"])
        for new in (old[::-1], panel(first=100), panel(tail=1250)):
            result = confirm(old, new)
            self.assertFalse(result["review"])
            self.assertEqual((result["selected"], result["cuts"]), ("native", old[0]["native"]))
        self.assertEqual(old, frozen)

    def test_malformed_gates_or_different_plan_rejected(self):
        old = panel()
        for change in (
            lambda p: p.pop(),
            lambda p: p[0].update(p[1]),
            lambda p: p[0].update(batch=True),
            lambda p: p[0].update(input="wrong"),
            lambda p: p[1]["patched"].pop(),
            lambda p: p[0].update(tail=p[0]["native"]),
            lambda p: p[1]["direct"].pop("tail_vs_original"),
            lambda p: p[0]["direct"]["tail"].update(passed=1),
        ):
            pair = deepcopy(old)
            change(pair)
            with self.assertRaises(ValueError):
                decide(pair)
        with self.assertRaisesRegex(ValueError, "changed onset plan"):
            confirm(old, panel(first=100, same=True))
        with self.assertRaisesRegex(ValueError, "changed onset plan"):
            confirm(old, [dict(r, prior_action="review_patch") for r in panel(tail=920)])
