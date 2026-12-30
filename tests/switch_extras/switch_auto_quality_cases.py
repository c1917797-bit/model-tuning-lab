"""Short synthetic answer generators. Never load a model or read production data."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_auto_quality as auto


def _arms(rows, fn):
    return {arm: auto.acquire(arm, rows, fn) for arm in auto.ARMS}


def _key(rows):
    reference = {row["prompt"]: row["answer"] for row in rows}
    return lambda prompt, cap: reference[prompt]


class AutoQuality(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "private.jsonl"

    def load(self, *rows, dataset="business", **opts):
        data = json.dumps(rows) if dataset == "longbenchv2" else "\n".join(map(json.dumps, rows))
        self.path.write_text(data, encoding="utf-8")
        return auto.suite(self.path, dataset=dataset, **opts)

    def test_default_repeats_real_callbacks_in_order_without_labels(self):
        rows = auto.suite()
        calls = []
        key = _key(rows)

        def answer(prompt, cap):
            self.assertTrue(prompt.startswith("<|im_start|>user\n"))
            self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))
            calls.append((prompt, cap))
            return key(prompt, cap)

        raw = _arms(rows, answer)
        self.assertEqual(calls, [(r["prompt"], 4) for r in rows] * 9)
        report = auto.compare(json.loads(json.dumps(raw)))
        self.assertTrue(report["passed"])
        self.assertFalse(
            report["veto"] or report["quality_evidence"] or report["truncation_checked"]
        )
        self.assertEqual(len(report["pairs"]), 3)
        self.assertEqual(report["scores"]["new_optimized"]["correct"], 12)
        wrong = auto.compare(_arms(rows, lambda p, n: ""))
        self.assertIn("no_correct_target_answer", wrong["reasons"])

    def test_sensitive_loss_veto_despite_identical_accuracy(self):
        rows = self.load(
            dict(
                question="private-a",
                answer="private-label1",
                category="private-group",
                sensitive=True,
            ),
            dict(
                question="private-b",
                answer="private-label2",
                category="private-group",
                sensitive=False,
            ),
        )
        key = _key(rows)

        def predict(index):
            return lambda p, n: key(p, n) if p == rows[index]["prompt"] else "private-miss"

        arms = _arms(rows, predict(1))
        arms["old_native"] = auto.acquire("old_native", rows, predict(0))
        report = auto.compare(arms)
        panel = report["pairs"]["old_native_to_new_optimized"]
        self.assertEqual(panel["overall"]["verdict"], "within_limits")
        self.assertEqual(panel["sensitive_losses"], 3)
        self.assertEqual([q["wins"] for q in panel["questions"]], [0, 3])
        self.assertIn("old_native_to_new_optimized.sensitive_loss", report["reasons"])
        self.assertTrue(report["veto"])
        self.assertNotIn("private-", json.dumps([arms, report]))

    def test_sft_preserves_prior_turns_and_never_prompts_with_final_label(self):
        rows = self.load(
            dict(
                messages=[
                    dict(role=r, content=c)
                    for r, c in (
                        ("system", "rules"),
                        ("user", "first"),
                        ("assistant", "previous"),
                        ("user", "next"),
                        ("assistant", "hidden-final"),
                    )
                ]
            ),
            dict(instruction="copy", input="input", output="second-hidden"),
            dataset="sft",
            max_tokens=8,
        )
        self.assertIn("<|im_start|>assistant\nprevious", rows[0]["prompt"])
        self.assertNotIn("hidden-final", rows[0]["prompt"])
        self.assertNotIn("second-hidden", rows[1]["prompt"])
        self.assertEqual(rows[1]["max_tokens"], 8)
        arms = _arms(rows, _key(rows))
        self.assertTrue(auto.compare(arms)["passed"])
        self.assertNotIn("hidden", json.dumps(arms))

    def test_pinned_gsm_and_longbench_use_original_build_and_score(self):
        gsm = self.load(dict(question="six times seven", answer="work #### 42"), dataset="gsm8k")
        self.assertIn("Question: six times seven", gsm[0]["prompt"])
        self.assertEqual(gsm[0]["max_tokens"], 1024)
        parsed = _arms(gsm, lambda p, n: "<think>91</think>answer:42\nQuestion: 123")
        self.assertTrue(auto.compare(parsed)["passed"])
        long = self.load(
            dict(
                _id="lb",
                context="a staged check",
                question="choose",
                choice_A="1",
                choice_B="2",
                choice_C="3",
                choice_D="4",
                length="long",
                difficulty="easy",
                answer="B",
            ),
            dataset="longbenchv2",
        )
        self.assertIn("(B) 2", long[0]["prompt"])
        good = _arms(long, lambda p, n: "The correct answer is (B)")
        self.assertTrue(auto.compare(good)["passed"])
        bad = _arms(long, lambda p, n: "The correct answer is (D)")
        self.assertTrue(auto.compare(bad)["veto"])

    def test_unlabelled_rewrite_wrong_answer_duplicate_and_ambiguous_sources(self):
        unlabeled = dict(
            question="<|im_start|>user\ntest<|im_end|>\n<|im_start|>assistant", answer=""
        )
        for row in (unlabeled, dict(question="test"), dict(question="test", answer="  ")):
            with self.assertRaises(ValueError):
                self.load(row)
        with self.assertRaises(ValueError):
            self.load(dict(question="test", answer="42"), dataset="gsm8k")
        with self.assertRaises(ValueError):
            self.load(dict(question="test", answer="42"), dict(question="test", answer="43"))
        with self.assertRaises(ValueError):
            self.load(dict(messages=[dict(role="user", content="no answer")]), dataset="sft")
        self.path.write_text('{"question":"ok","answer":"a","answer":"b"}', encoding="utf-8")
        with self.assertRaises(ValueError):
            auto.suite(self.path)
        with self.assertRaisesRegex(ValueError, "local quality"):
            auto.suite("//nonlocal.invalid/not-used")

    def test_unstable_text_wrong_arm_and_relabelled_result_fail(self):
        rows = auto.suite()
        arms = _arms(rows, _key(rows))
        key = _key(rows)
        calls = iter(range(12))
        arms["new_optimized"] = auto.acquire(
            "new_optimized", rows, lambda p, n: key(p, n) + (" " if next(calls) == 0 else "")
        )
        report = auto.compare(arms)
        self.assertIn("optimized_output_drift", report["reasons"])
        self.assertIn("new_optimized.unstable", report["reasons"])
        with self.assertRaises(ValueError):
            auto.compare(dict(arms, old_native=arms["new_native"]))
        with self.assertRaises(ValueError):
            auto.compare(
                dict(arms, old_native=auto.acquire("old_native", auto.suite(max_tokens=7), key))
            )
        rec = arms["new_native"]
        rec["rounds"][0][0]["correct"] = False
        rec["score"] = auto._score(rec["rounds"])
        rec["record_sha256"] = auto.digest({k: v for k, v in rec.items() if k != "record_sha256"})
        with self.assertRaises(ValueError):
            auto.compare(arms)


if __name__ == "__main__":
    unittest.main()
