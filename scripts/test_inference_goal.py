"""Run with python3 -B scripts/test_inference_goal.py."""
from pathlib import Path
import runpy
import unittest

check = runpy.run_path(str(Path(__file__).with_name("check-task-ledger.py")))["check_objective"]
CURRENT = "两档最终目标为三轮正式配对整模输出吞吐增益中位数各 ≥10%，且各档各任务精度相对损失 <1%。"


class InferenceGoalTest(unittest.TestCase):
    def test_current(self):
        check(CURRENT + "单档达到 10% 可启动精度评测。")
        check("两档分别达成整模型输出吞吐三轮正式 A/B 配对提升中位数 >=10%，"
              "并且每档每项任务精度相对损失严格小于 1％。")
        check(CURRENT + "原零回退规则和自由调度逐 token 结果分列诊断，原数值门槛保持。")
        check(CURRENT + "不要求逐题零回退。")

    def test_conflicts(self):
        for text in (CURRENT.replace("10%", "30%"),
                     CURRENT + "10% 只触发精度评测。",
                     CURRENT + "最终目标为30%。",
                     CURRENT.replace("两档", "单档"),
                     CURRENT.replace("三轮", "单轮"),
                     CURRENT.replace("整模", "单算子"),
                     CURRENT.replace("各档各任务", "各档平均"),
                     CURRENT.replace("精度相对损失", "精度损失"),
                     CURRENT.replace("各档各任务精度相对损失 <1%", "精度无损"),
                     CURRENT + "同时要求逐题零回退。",
                     CURRENT + "零回退作为最终验收条件。",
                     CURRENT + "采用各任务相对损失 <2%。",
                     CURRENT + "精度相对损失上限为≤1%。"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                check(text)

    def test_strict_relative_limit(self):
        for value in ("≤1%", "<=1%", "＜=1%", "不超过1%", "<1个百分点", "<2%", "<0.1%"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check(CURRENT.replace("<1%", value))


if __name__ == "__main__":
    unittest.main()
