"""Portable HYPIC aggregate fixtures, without any individual prompt or response."""

import json
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[2] / "scripts"), *sys.path]):
    import switch_hypic_history as history


def fixture():
    verification = dict(
        sha256="b" * 64,
        report=history.REPORT,
        natural=dict(n=381, native=28, cold=351, hot=2, prompt_tokens=8901843, reused_tokens=32768),
        matched=dict(
            n=381,
            A=dict(correct=165, truncated=205, unparsed=7),
            B=dict(correct=172, truncated=202, unparsed=8),
            loss_pp=-700 / 381,
            relative_loss_pct=-700 / 165,
            option_changes=53,
            finish_changes=45,
        ),
        challenge=dict(n=8, cold=0, native=0, hot=8),
        identical_challenge=0,
        full_paper_reproduced=False,
    )
    doc = dict(id="exp-20261218-hypic-auto-030", status="completed", verification=verification)
    lines = [
        "Qwen3.8-27B BF16、TP4 vLLM-Ascend 0.30.0 hypic-prefix 0.2.0.dev1",
        "两组均关闭原生 APC 和 MTP LongBench v2 重建 127 题",
        "每轮输入 2967281 token 两题试跑不计分",
        verification["sha256"],
        "选项有 53 次变化，结束类型有 45 次变化，无法提取选项分别为 7、8 次",
        "easy 为 63/129 → 62/129 1.59% hard 为 102/252 → 110/252",
        "| 直接原生 | 28 | 8 | 9 |",
        "| 计算并保存状态 | 351 | 157 | 163 |",
        "| 实际恢复 | 2 | 0 | 0 |",
        "真实命中仅 2/381，复用 32768/8901843 个输入 token",
        "后两轮零命中 含试跑的自然阶段每秩共发布 353 次，累计写入有效载荷约 98.04 GiB，只恢复 2 次",
        "完整输出相同 0/8",
    ]
    for i, n, a, b, lost, gained, ta, tb in (
        (1, 127, 57, 59, 4, 6, 68, 64),
        (2, 127, 54, 56, 4, 6, 69, 71),
        (3, 127, 54, 57, 5, 8, 68, 67),
        ("汇总", 381, 165, 172, 13, 20, 205, 202),
    ):
        lines.append(
            f"| {i} | {a}/{n}，{100 * a / n:.2f}% | {b}/{n}，{100 * b / n:.2f}% | "
            f"{100 * (a - b) / n:.2f} | {100 * (a - b) / a:.2f}% | {lost} / {gained} | {ta} / {tb} |"
        )
    return doc, "\n".join(lines)


class HypicHistory(unittest.TestCase):
    def assert_summary(self, result):
        self.assertEqual(result, json.loads(json.dumps(result, allow_nan=False)))
        natural, q, w = result["natural"], result["quality"], result["writes"]
        self.assertEqual(natural["request_hit_rate"], 2 / 381)
        self.assertEqual(natural["hot_by_round"], [2, 0, 0])
        self.assertEqual(natural["token_coverage"], 32768 / 8901843)
        self.assertEqual(natural["routes"]["cold"]["n"], 351)
        self.assertEqual(natural["routes"]["hot"]["correct_b"], 0)
        self.assertEqual(natural["routes"]["native"]["correct_a"], 8)
        self.assertEqual((q["lost"], q["gained"]), (13, 20))
        self.assertAlmostEqual(q["loss_pp"], -700 / 381)
        self.assertAlmostEqual(q["easy"]["relative_loss_pct"], 100 / 63)
        self.assertEqual(w["publications_per_rank_including_warmup"], 353)
        self.assertIsNone(w["peak_gib"])
        self.assertFalse(
            any(
                result[k]
                for k in (
                    "lossless_verified",
                    "performance_evidence",
                    "item_level_verified",
                    "service_training",
                    "quality_accepted",
                )
            )
        )

    def test_summary_separates_routes_and_warmup(self):
        self.assert_summary(history._summary(*fixture()))

    def test_reject_contradictory_summary_even_without_git(self):
        doc, text = fixture()
        for source, target in (
            ("4 / 6", "5 / 6"),
            ("28 | 8", "28 | 7"),
            ("2/381，", "3/381，"),
            ("32768/", "32767/"),
            ("353 次", "351 次"),
            ("62/129", "63/129"),
            ("205 / 202", "205 / 203"),
            ("0/8", "8/8"),
            ("b" * 64, "a" * 64),
        ):
            with self.subTest(field=source), self.assertRaises(ValueError):
                history._summary(doc, text.replace(source, target))
        doc["verification"]["natural"]["hot"] = True
        with self.assertRaises(ValueError):
            history._summary(doc, text)

    def test_missing_object_fails_closed_without_fetch(self):
        missing = subprocess.CompletedProcess([], 128, b"")
        with patch.object(history.subprocess, "run", return_value=missing) as run:
            with self.assertRaisesRegex(history.HistoryUnavailable, "Missing local HYPIC history"):
                history.audit()
        command = run.call_args.args[0]
        self.assertIn("--no-lazy-fetch", command)
        self.assertEqual(command[-1], history.COMMIT + ":" + history.RECORD)
        self.assertEqual(run.call_args.kwargs["env"]["GIT_NO_LAZY_FETCH"], "1")
        self.assertEqual(run.call_args.kwargs["env"]["GIT_ALLOW_PROTOCOL"], "")
        run.assert_called_once()

    def test_wrong_blob_content_is_not_missing_history(self):
        with patch.object(
            history.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, b"{}")
        ):
            with self.assertRaisesRegex(ValueError, "inconsistent"):
                history.audit()

    def test_pinned_objects_when_available(self):
        try:
            result = history.audit()
        except history.HistoryUnavailable as exc:
            self.assertIn(history.COMMIT, str(exc))
            return
        self.assert_summary(result)
        self.assertEqual(result["source_sha256"], history.PINS)


if __name__ == "__main__":
    unittest.main()
