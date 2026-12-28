"""Synthetic tests for three-way free cohort scoring, no model or original answers."""
from hashlib import sha256
from types import SimpleNamespace
import unittest

import cohort355 as c


def grade(text, key):
    match = c.gold.pair186.FIRST.match(text)
    label = match[1] if match else None
    return dict(prediction=label, gold=key, correct=label == key)


def judge(text, stop="stop", payload=None):
    prompt = [4, 9]
    response = ([1, 2], text, stop, None)
    key = (c.packet_hash(prompt), "D", ("red", "green", "blue", "white"))
    return c.judgement(response, key, prompt, SimpleNamespace(mmlu_grade=grade), payload)


class TestCohort(unittest.TestCase):
    def test_scoring_frozen_and_expanded(self):
        e = judge("A sentence\nD. white")
        self.assertEqual(e.grades, ("wrong", "unknown", "unknown", "correct"))
        self.assertEqual(judge("D. white", "length").grades, ("correct", "unknown", "unknown", "unknown"))
        self.assertEqual(judge("D. blue").grades[-1], "unknown")
        self.assertEqual(judge("D.\n**D**").grades, ("correct",)*4)

    def test_legacy_record_binding(self):
        payload = dict(finish="stop", text=sha256(b"D").hexdigest(),
                       last=True, correct=True, missing=False, length=2, ids=c.packet_hash([1, 2]))
        self.assertEqual(judge("D", payload=payload), judge("D"))
        for changes in (dict(ids="abc"), dict(length=3), dict(text="abc"), dict(correct=False),
                        dict(last=False), dict(finish="length"), dict(missing=True)):
            with self.assertRaises(ValueError):
                judge("D", payload=dict(payload, **changes))

    def test_three_way_sets_and_losses(self):
        yes, no, trunc = judge("D"), judge("B"), judge("text", "length")
        data = [(1, (yes, no, yes), True, False, False),
                (2, (yes, yes, no), False, True, True),
                (3, (yes, no, trunc), True, True, True),
                (4, (no, no, yes), False, True, True)]
        out = c.summary(data, verbose=True)
        self.assertEqual(out["token_change_sets"], dict(recovered=[1], introduced=[2,4], retained_loss=[3]))
        self.assertEqual(out["exact_vs_A"], [2,1])
        for profile in out["scores"].values():
            self.assertEqual(profile["correct"], [3,1,2])
            self.assertEqual(profile["introduced"], [2])
            self.assertEqual(profile["recovered"], [1])
            self.assertEqual(profile["retained_loss"], [3])
            self.assertEqual(profile["rc2_losses_reproduced"], [2,3])
            self.assertEqual(profile["rc2_wrong"], [2])
            self.assertEqual(profile["rc2_length"], [3])
            self.assertEqual(profile["rc2_gain"], [4])
            self.assertEqual(profile["old_to_rc2_lost"], [2])
            self.assertEqual(profile["old_to_rc2_gained"], [1, 4])

    def test_removed_win_is_invisible_to_native_loss_count(self):
        yes, no = judge("D"), judge("B")
        out = c.summary([(5, (no, yes, no), True, False, False)])
        for profile in out["scores"].values():
            self.assertEqual(profile["introduced"], [])
            self.assertEqual(profile["rc2_lost"], [])
            self.assertEqual(profile["old_to_rc2_lost"], [5])
            self.assertEqual(profile["prior_wins_removed"], [5])

    def test_incomplete_or_duplicate_set_fails(self):
        yes, no = judge("D"), judge("B")
        v = (0, (yes, yes, no), False, True, True)
        for group in ([], [v, v], [(*v[:4], False)], [(*v[:3], False, False)]):
            with self.assertRaises(ValueError):
                c.summary(group)


if __name__ == "__main__":
    unittest.main()
