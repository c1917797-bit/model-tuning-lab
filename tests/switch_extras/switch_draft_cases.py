"""Multiple independent draft heads, exact rollback and counted CPU target calls."""

import json
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
try:
    from switch_cpu import Cell, baseline_gate, prepare, pair
    from switch_draft import DraftWindow
finally:
    sys.path.pop(0)


class DraftTests(unittest.TestCase):
    def setUp(self):
        threads = torch.get_num_threads()
        self.addCleanup(torch.set_num_threads, threads)
        torch.set_num_threads(1)
        self.spec = json.loads((ROOT / "configs/switch_p0_cpu.json").read_text())
        self.baseline = self.spec["baseline"]

    def test_heads_have_no_prompt_leakage(self):
        first, second = Cell(16, 32), Cell(16, 32)
        second.prompts.zero_()
        a = first.fit_drafter()
        b = second.fit_drafter()
        self.assertTrue(torch.equal(a.weights, b.weights))
        self.assertEqual(a.weights.shape, (9, 4, 32))
        scores = a(torch.arange(8, dtype=torch.float32).reshape(1, 8), 4)
        self.assertFalse(torch.equal(scores[:, 0], scores[:, 1]))

    def test_multi_step_and_truncated_final_window(self):
        cell = Cell(16, 32)
        ref, expected, _ = cell.generate(self.baseline, 8)
        for depth in (1, 2, 3, 4):
            with self.subTest(depth=depth):
                calls = []

                def counted(a, b):
                    calls.append(a.shape)
                    return baseline_gate(a, b)

                out, state, info = cell.generate(dict(self.baseline, mtp=depth), 8, counted)
                self.assertEqual(out, ref)
                self.assertTrue(torch.equal(state, expected))
                self.assertEqual(calls, [(16, 64)] * 8)
                self.assertEqual(info["windows"], (7 + depth - 1) // depth)
                self.assertEqual(info["proposed"], 16 * 7)
                self.assertEqual(sum(info["accepted_by_head"]), info["accepted"])
                self.assertEqual(info["accepted"] + info["rejected"] + info["discarded"], 16 * 7)
                if depth == 2:
                    self.assertGreater(info["accepted_by_head"][1], 0)
                    self.assertGreater(info["rejected"], 0)

    def test_mismatch_then_accidental_rematch(self):
        # Row 0 has a failed first guess, row 1 has a failed second guess.
        def drafter(hidden, count):
            return torch.nn.functional.one_hot(torch.tensor([[0, 2, 3], [1, 0, 3]]), 4).float()

        def advance(state, token):
            result = 10 * state + token[:, None]
            return result, result.float()

        empty = torch.zeros(2, 1, dtype=torch.long)
        window = DraftWindow(empty, empty.float(), drafter, 3, advance, final=False, vocab=4)
        for token, state in ((1, 1), (2, 12), (3, 123)):
            committed, _ = window.verify(torch.full((2,), token))
            self.assertEqual(committed.tolist(), [[state], [state]])
        self.assertEqual(window.accepted, [1, 0, 0])
        self.assertEqual(window.rejected, [1, 1, 0])
        with self.assertRaisesRegex(ValueError, "exhausted"):
            window.verify(torch.ones(2, dtype=torch.long))

    def test_custom_head_cannot_corrupt_target(self):
        def alternate(hidden, count):
            hidden.fill_(float("nan"))
            return torch.zeros(len(hidden), count, 32)

        cell = Cell(16, 32, drafter=alternate)
        for length in (1, 7):
            ref, state, _ = cell.generate(self.baseline, length)
            tokens, actual, _ = cell.generate(dict(self.baseline, mtp=3), length)
            self.assertEqual(tokens, ref)
            self.assertTrue(torch.equal(state, actual))
        cell.drafter = lambda h, k: torch.full((len(h), k, 32), float("nan"))
        with self.assertRaisesRegex(ValueError, "bad draft logits"):
            cell.generate(dict(self.baseline, mtp=2), 8)

    def test_paired_record_and_traced_recurrence(self):
        cell = Cell(16, 32)
        case, reference, state = prepare(cell, self.spec)
        record = pair(case, "draft_graph", cell, reference, state, baseline_gate)
        for rows in record["rounds"]:
            for row in rows:
                self.assertEqual(row["draft_proposed"], 0 if row["arm"] == "control" else 112)
                self.assertEqual(
                    [x["answer_sha256"] for x in row["requests"]],
                    [x["answer_sha256"] for x in reference],
                )
