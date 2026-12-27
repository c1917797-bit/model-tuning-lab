"""Run with python3 -B scripts/test_inference_goal.py."""
from pathlib import Path
import runpy
import unittest

check = runpy.run_path(str(Path(__file__).with_name("check-task-ledger.py")))["check_objective"]
CURRENT = "两档最终目标为三轮正式配对整模输出吞吐增益中位数各 ≥10% 且精度无损。"


class InferenceGoalTest(unittest.TestCase):
    def test_current(self):
        check(CURRENT + "单档达到 10% 可启动精度评测。")
        check("两档分别达成整模型输出吞吐三轮正式 A/B 配对提升中位数 ≥10%，并且精度无损。")

    def test_conflicts(self):
        for text in (CURRENT.replace("10%", "30%"),
                     CURRENT + "10% 只触发精度评测。",
                     CURRENT + "最终目标为30%。",
                     CURRENT.replace("两档", "单档"),
                     CURRENT.replace("三轮", "单轮"),
                     CURRENT.replace("精度无损", "容许退步")):
            with self.subTest(text=text), self.assertRaises(ValueError):
                check(text)


if __name__ == "__main__":
    unittest.main()
