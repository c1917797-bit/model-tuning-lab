"""Small CPU tensors, synthetic model outputs and a deterministic nanosecond clock."""

from copy import deepcopy
from itertools import permutations
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest


ARMS = ("old_native", "new_native", "new_last")
PROMPTS = [[1, 2, 3], [4, 5, 6, 7]]


class PairTiming(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
        cls.addClassCleanup(sys.path.pop, 0)
        import torch
        import switch_pair_timing as timing
        from switch_state_capture import weights

        cls.timing = timing
        cls.weight_id = staticmethod(weights)
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

        class Fake(torch.nn.Module):
            def __init__(self, model_type, offset):
                super().__init__()
                self.config = SimpleNamespace(
                    model_type=model_type,
                    vocab_size=32,
                    max_position_embeddings=32,
                    _attn_implementation="eager",
                )
                self.bias = torch.nn.Parameter(torch.tensor([float(offset)], device="cpu"))
                self.calls = []
                self.fault = None

            def forward(self, *, input_ids, use_cache, past_key_values, logits_to_keep):
                assert torch.is_inference_mode_enabled() and input_ids.device.type == "cpu"
                assert use_cache is True and torch.get_num_threads() == 1
                start = past_key_values is None
                length = input_ids.shape[1]
                depth = 0 if start else past_key_values.get_seq_length()
                self.calls.append((logits_to_keep, depth, input_ids.tolist()[0]))
                self.clock.tick += self.clock.costs[logits_to_keep][int(not start)]
                if self.fault == "length_cost" and length == 4 and not logits_to_keep:
                    self.clock.tick += 200
                target = (int(input_ids[0, -1]) + int(self.bias.item())) % 32
                if self.fault == "different" and logits_to_keep:
                    target = (target + 1) % 32
                if self.fault == "unstable" and len(self.calls) == 1:
                    target = (target + 2) % 32
                n = length if self.fault == "all_rows" else (logits_to_keep or length)
                logits = torch.zeros(1, n, 32, device="cpu")
                logits[..., target] = float("nan") if self.fault == "nan" else 1
                cache = SimpleNamespace(get_seq_length=lambda: depth + length)
                return SimpleNamespace(
                    logits=logits, past_key_values=None if self.fault == "cache" else cache
                )

        cls.Fake = Fake

    def setUp(self):
        self.old = self.Fake("qwen3", 1).eval()
        self.new = self.Fake("qwen3_next", 2).eval()
        self.old.clock = self.new.clock = SimpleNamespace(tick=1, costs=((100, 25), (50, 25)))

    def measure(self):
        return self.timing.measure(self.old, self.new, PROMPTS, clock=lambda: self.old.clock.tick)

    def test_six_crossed_triplets_actual_cache_and_greedy_paths(self):
        raw = self.measure()
        self.assertEqual(len(self.old.calls), 2 * 7 * 4)
        self.assertEqual(len(self.new.calls), 2 * len(self.old.calls))
        self.assertEqual(
            self.new.calls[:4], [(0, 0, [1, 2, 3]), (0, 3, [5]), (0, 4, [7]), (0, 5, [9])]
        )
        self.assertEqual(sum(call[0] for call in self.new.calls), len(self.old.calls))
        for prompt in raw["prompts"]:
            orders = [tuple(row["arm"] for row in r) for r in prompt["rounds"][1:]]
            self.assertCountEqual(orders, list(permutations(ARMS)))
        report = self.timing.review(json.loads(json.dumps(raw)))
        self.assertTrue(report["passed"])
        self.assertEqual(report["selected"], "new_last")
        self.assertEqual(report["arms"]["new_last"]["mean_ttft_ms"], 0.00005)
        self.assertEqual(report["arms"]["new_last"]["throughput_tps"], 4e9 / 125)
        self.assertFalse(report["deployment_permitted"])
        self.assertFalse(report["performance_evidence"])

    def test_pool_durations_by_order_across_inputs_in_either_direction(self):
        self.new.fault = "length_cost"
        for old_type, new_type in (("qwen3_next", "qwen3"), ("qwen3", "qwen3")):
            self.old.config.model_type = old_type
            self.new.config.model_type = new_type
            report = self.timing.review(self.measure())
            pooled = report["comparisons"]["new_native_to_new_last"]
            self.assertEqual(pooled["throughput"]["ratios"], [550 / 250] * 6)
            self.assertEqual(pooled["ttft"]["pooled_ratio"], 400 / 100)
            self.assertEqual(pooled["tpot"]["pooled_ratio"], 1)
            growth = report["comparisons"]["old_native_to_new_native"]
            self.assertEqual(growth["throughput"]["pooled_ratio"], 350 / 550)
            for prompt, native_ns in zip(report["prompts"], (175, 375)):
                pair = prompt["comparisons"]["new_native_to_new_last"]
                self.assertEqual(pair["throughput"]["pooled_ratio"], native_ns / 125)

    def test_verified_bindings_include_each_transition_and_the_warmup(self):
        raw = self.measure()
        pins = dict(old=self.weight_id(self.old), new=self.weight_id(self.new))
        answers = [
            {
                a: self.timing.digest(
                    [p[-1] + k * (1 if a == "old_native" else 2) for k in range(1, 5)]
                )
                for a in ARMS
            }
            for p in PROMPTS
        ]
        check = self.timing.verify_bindings
        self.assertTrue(check(raw, PROMPTS, pins, answers))
        self.assertFalse(check(raw, PROMPTS[::-1], pins, answers))
        self.assertFalse(check(raw, PROMPTS, dict(pins, new=pins["old"]), answers))
        self.assertFalse(check(raw, PROMPTS, pins, answers[::-1]))
        raw["prompts"][0]["rounds"][0][0]["answer_sha256"] = answers[1]["old_native"]
        self.assertFalse(check(raw, PROMPTS, pins, answers))

    def test_neutral_or_slower_candidate_keeps_native_without_failing_identity(self):
        for costs in ((100, 25), (50, 40), (101, 25)):
            self.old.clock.costs = ((100, 25), costs)
            report = self.timing.review(self.measure())
            self.assertTrue(report["passed"])
            self.assertEqual(report["selected"], "new_native")
            self.assertTrue(report["selection_reasons"])

    def test_unstable_or_wrong_output_does_not_promote_a_faster_candidate(self):
        for model, fault in ((self.old, "unstable"), (self.new, "different")):
            model.fault = fault
            report = self.timing.review(self.measure())
            self.assertFalse(report["passed"])
            self.assertEqual(report["selected"], "new_native")
            self.assertTrue(report["reasons"])

    def test_invalid_cached_forward_or_input_is_rejected(self):
        for prompts in (PROMPTS[:1], PROMPTS * 2, [[1], []], [[1], [True]], [[1], [32]]):
            with self.assertRaises(ValueError):
                self.timing.measure(self.old, self.new, prompts)
        self.assertFalse(self.old.calls or self.new.calls)
        for fault in ("cache", "nan", "all_rows"):
            self.new.fault = fault
            with self.subTest(fault=fault), self.assertRaises(ValueError):
                self.measure()

    def test_review_rejects_reordered_overlapping_or_forged_records(self):
        raw = self.measure()
        for mode in ("drop", "order", "width", "clock", "rate", "flag"):
            changed = deepcopy(raw)
            rounds = changed["prompts"][0]["rounds"]
            row = rounds[1][0]
            if mode == "drop":
                rounds.pop()
            elif mode == "order":
                rounds[1].reverse()
            elif mode == "width":
                row["logits_rows"][0] += 1
            elif mode == "clock":
                row["stamps_ns"] = rounds[0][0]["stamps_ns"]
            elif mode == "rate":
                row["throughput_tps"] *= 2
            else:
                row["logits_to_keep"] = False
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                self.timing.review(changed)


if __name__ == "__main__":
    unittest.main()
