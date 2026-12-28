"""Synthetic tests only. Live data stays on yyp."""
from hashlib import sha256
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import gold352 as g


def example():
    body = "A story\nAnswer: C"
    choice = dict(prompt_token_ids=[10], text=body, finish_reason="stop")
    record = dict(first="A", final="C", missing=False, correct=False, last=True,
                  text=sha256(body.encode()).hexdigest(), finish="stop")
    post = SimpleNamespace(mmlu_grade=lambda text, key:
                           dict(gold=key, prediction="A", correct=key == "A"))
    return record, (g.packet_hash([10]), "C", ("up", "down", "left", "right")), [10], choice, post


class Checks(unittest.TestCase):
    def test_terminal_syntax(self):
        for text in ["A", "Answer: A.", "**Answer: A**", "answer: **A**.", "Final answer: A.",
                     "why\n\n**Final Answer:** (A)\n", r"Answer: $\boxed{\text{A}}$",
                     r"\(\boxed{A}\)", "Correct answer: **(A)**"]:
            self.assertEqual(g.closing(text, "stop"), "A")
            self.assertIsNone(g.closing(text, "length"))
        for text in ["A word", "A or B", "B\nTherefore C", "D\nNo.", "", "A.B",
                     "Answer: [D", "**D", "C**", "a", r"\boxed{A,B}", "A\nConclusion"]:
            self.assertIsNone(g.closing(text, "stop"))

    def test_exact_choice_content(self):
        opts = ("one", "two", "three", "four")
        for line in ["(C) three", "Final answer: C. three", "**Answer:** C) three",
                     "**C. three**", "**C.** three", "C: three"]:
            self.assertEqual(g.literal("D\n"+line, "stop", opts), "C")
            self.assertIsNone(g.literal(line, "length", opts))
        for line in ["A one", "C. two", "A. two", "C. three more", "C. three\nexplanation",
                     "A. one or B. two", "three", "C. Three"]:
            self.assertIsNone(g.literal(line, "stop", opts))

    def test_independent_keys_and_prompts(self):
        r, key, prompt, c, post = example()
        row = g.regrade(r, key, prompt, c, post)
        self.assertEqual(row.grades, ("wrong", "correct", "correct", "correct"))
        self.assertEqual(row.conservative, "U")
        for changes in (dict(correct=True), dict(last=False), dict(first="B"),
                        dict(missing=True), dict(finish="length"), dict(text="0")):
            with self.assertRaises(ValueError):
                g.regrade(dict(r, **changes), key, prompt, c, post)
        for k in [(key[0], "B", key[2]), (g.packet_hash([11]), "C", key[2])]:
            with self.assertRaises(ValueError):
                g.regrade(r, k, prompt, c, post)

    def test_identity_conflict(self):
        d, rows = g.duplicates({1: ("x", "A", ()), 2: ("x", "D", ()), 3: ("y", "B", ())})
        self.assertEqual(rows, {1, 2})
        self.assertEqual(d["conflicting_gold_groups"], 1)

    def test_pairs(self):
        left = {1: ("correct",)*4, 2: ("correct", "unknown", "wrong", "wrong")}
        right = {1: ("unknown", "correct", "correct", "correct"), 2: ("wrong", "unknown", "correct", "correct")}
        left = {i:g.Observation(v, (str(i), "stop"), "T" if i == 1 else "U") for i,v in left.items()}
        right = {i:g.Observation(v, (str(i+2), "stop"), "T" if i == 1 else "U") for i,v in right.items()}
        with patch.object(g, "STAGES", [13]):
            old = dict(last_correct=[1, 1], last_parsed=[1, 1])
            r = g.profile({13: (left, right)}, left, old)
            self.assertEqual(r["scores"]["frozen"]["correct"], [2, 0])
            self.assertEqual(r["scores"]["formatted"]["correct"], [1, 2])
            self.assertEqual(len(r["frozen_losses_by_terminal_formatted_literal"]), 2)
            self.assertEqual(r["literal_transitions"], {"wrong_to_correct":[2]})
            self.assertEqual(r["conflict_withheld"]["worst_net"]["pct"], 50)
            invalid = right | {1: right[1]._replace(identity=left[1].identity)}
            with self.assertRaises(ValueError):
                g.profile({13: (left, invalid)}, left, old)
            with self.assertRaises(ValueError):
                g.profile({13: (left, right)}, {1: None}, old)


if __name__ == "__main__":
    unittest.main()
